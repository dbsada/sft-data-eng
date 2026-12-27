"""FinanceReasoning scoring (0.2 % relative tolerance) and student evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from sft.config import data_dir, hf_id, prompt, results_dir, task_config

_NUMBER = re.compile(r"[-+]?\d[\d,]*\.?\d*")
_WORD_PLACES = {"single": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def parse(text: str | None):
    """The first numeric value in a JSON object, or the first number in the text."""
    if not text:
        return None
    from sft.output import extract_output
    body = extract_output(text)
    for start, char in enumerate(body):
        if char != "{":
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(body[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            for key in ("answer", "value", "output"):
                if key in value:
                    return _to_number(value[key])
    match = _NUMBER.search(body)
    return _to_number(match.group(0)) if match else None


def _to_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.replace(",", "").replace("$", "").strip()
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def rounding_places(question: str | None) -> int | None:
    """Decimal places requested by a FinanceReasoning question, if any."""
    text = (question or "").lower()
    match = re.search(r"(single|one|two|three|four|five) decimal", text)
    if match:
        return _WORD_PLACES[match.group(1)]
    if "nearest cent" in text or "closest cent" in text:
        return 2
    integer_phrases = (
        "nearest integer", "nearest whole number", "nearest dollar",
        "nearest whole dollar", "closest dollar", "nearest euro",
        "nearest million", "nearest billion", "nearest whole million",
        "nearest whole billion", "nearest percentage", "as an integer",
        "integer value", "integer number", "whole number",
    )
    if any(phrase in text for phrase in integer_phrases):
        return 0
    return None


def correct(label, prediction, question: str | None = None) -> bool:
    if prediction is None or label is None:
        return False
    places = rounding_places(question)
    value = round(float(prediction), places) if places is not None else float(prediction)
    eps = abs(float(label)) * 0.002
    return float(label) - eps <= value <= float(label) + eps


def load_cases(split: str | None = None) -> list[dict]:
    split = split or task_config("financial-qa")["evaluation"]["split"]
    path = data_dir("financial-qa", "benchmark") / f"{split}.json"
    rows = json.loads(path.read_text())
    out = []
    for row in rows:
        out.append({
            "id": row["question_id"], "split": split,
            "question": row["question"], "context": row["context"],
            "function": row.get("function") or "",
            "label": row["ground_truth"],
        })
    return out


def _prompt_text(case: dict, template: str) -> str:
    return template.format(question=case["question"], context=case["context"],
                           function_block=(f"\nFunction:\n{case['function']}\n"
                                           if case["function"] else ""))


def evaluate(model: str, label: str, adapter: str | None = None,
             model_path: str | None = None, split: str | None = None,
             limit: int = 0, reuse: bool = True) -> Path:
    """Evaluate one student configuration; cases that exceed the window count as wrong."""
    from mlx_lm import batch_generate, load
    import mlx.core as mx
    from transformers import AutoTokenizer

    cfg = task_config("financial-qa")
    split = split or cfg["evaluation"]["split"]
    all_rows = load_cases(split)
    cases = all_rows[:limit] if limit else all_rows
    student_prompt = prompt("financial-qa", "student")
    path = results_dir("financial-qa", "evals") / f"{label}_{split}.jsonl"
    if reuse and path.exists():
        loaded = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if [row.get("id") for row in loaded] == [case["id"] for case in cases]:
            for row, case in zip(loaded, cases):
                row["ok"] = correct(case["label"], row.get("prediction"), case["question"])
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in loaded))
            hits = sum(bool(row["ok"]) for row in loaded)
            print(f"{label} {split}: {hits}/{len(loaded)} = {hits / len(loaded):.1%} (cached)")
            return path

    probe = AutoTokenizer.from_pretrained(hf_id(model))
    room = []
    for case in cases:
        content = _prompt_text(case, student_prompt)
        length = len(probe.apply_chat_template([{"role": "user", "content": content}],
                                               tokenize=True, add_generation_prompt=True,
                                               return_dict=False))
        if length <= cfg["max_seq_length"]:
            room.append((case, content))
    net, tok = load(model_path or hf_id(model), adapter_path=adapter)
    prompts = [tok.apply_chat_template([{"role": "user", "content": content}],
                                       tokenize=True, add_generation_prompt=True,
                                       return_dict=False)
               for _, content in room]
    texts = []
    batch = cfg["evaluation"]["batch_size"]
    for start in range(0, len(prompts), batch):
        texts += batch_generate(net, tok, prompts[start:start + batch],
                                max_tokens=cfg["evaluation"]["max_tokens"]).texts
        mx.clear_cache()

    by_id = {}
    for (case, _), text in zip(room, texts):
        prediction = parse(text)
        by_id[case["id"]] = (correct(case["label"], prediction, case["question"]), prediction, text[:300])
    out = []
    for case in cases:
        if case["id"] in by_id:
            ok, prediction, raw = by_id[case["id"]]
            out.append({"id": case["id"], "ok": ok, "prediction": prediction, "raw": raw})
        else:
            out.append({"id": case["id"], "ok": False, "prediction": None,
                        "raw": "exceeds context window"})
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out))
    hits = sum(bool(row["ok"]) for row in out)
    print(f"{label} {split}: {hits}/{len(out)} = {hits / len(out):.1%}")
    return path


def evaluate_teacher(force: bool = False, split: str | None = None, max_token: int | None = None) -> Path:
    """Run the teacher prompt over FinanceReasoning and store results/financial-qa/evals/teacher_{split}.jsonl."""
    from dataclasses import replace
    from transformers import AutoTokenizer
    from sft.config import teacher_config
    from sft.llm import Teacher

    cfg = task_config("financial-qa").get("teacher_evaluation", {})
    split = split or cfg.get("split", task_config("financial-qa")["evaluation"]["split"])
    max_tokens = max_token or cfg.get("max_tokens", 400)
    path = results_dir("financial-qa", "evals") / f"teacher_{split}.jsonl"
    if path.exists() and not force:
        print(f"teacher {split}: cached ({path})")
        return path

    all_rows = load_cases(split)
    template = prompt("financial-qa", "student")
    probe = AutoTokenizer.from_pretrained(hf_id("qwen2.5-0.5b"))
    rows = [c for c in all_rows
            if len(probe(template.format(question=c["question"], context=c["context"],
                                         function_block=""), truncation=False)["input_ids"])
            <= task_config("financial-qa")["max_seq_length"]]
    teacher = Teacher(config=replace(teacher_config(), concurrency=12))
    completions = teacher.complete_many(
        [[{"role": "user", "content": template.format(
            question=c["question"], context=c["context"],
            function_block=(f"\nFunction:\n{c['function']}\n" if c["function"] else ""))}]
         for c in rows], max_tokens=max_tokens)
    if all(c.error for c in completions):
        raise SystemExit(f"teacher {split}: all calls failed: {completions[0].error}")
    by_id = {}
    for case, completion in zip(rows, completions):
        prediction = parse(completion.text)
        by_id[case["id"]] = {"id": case["id"], "split": split,
                             "ok": correct(case["label"], prediction, case["question"]),
                             "prediction": prediction, "error": completion.error}
    out = []
    for case in all_rows:
        out.append(by_id.get(case["id"], {
            "id": case["id"], "split": split, "ok": False, "prediction": None,
            "error": "exceeds context window",
        }))
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out))
    hits = sum(bool(row["ok"]) for row in out)
    print(f"teacher {split}: {hits}/{len(out)} = {hits / len(out):.1%} -> {path}")
    return path
