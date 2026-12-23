"""Synthetic financial statements, computed answers, reasoning traces and chat datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import replace

from sft.config import TEACHER, data_dir, message_tokens, prompt, task_config, teacher_config
from sft.llm import Teacher
from sft.tasks.financial_qa.execute import execute, flatten
from sft.tasks.financial_qa.score import correct, parse

MODEL = TEACHER
_THINK = re.compile(r"<think\b[^>]*>(.*?)</think\s*>", re.S)


def context_key(row: dict) -> str:
    payload = json.dumps(row["context"], sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def trace_key(row: dict) -> str:
    """Stable key for a pair/trace, including the context so repeated Q/A stay distinct."""
    payload = json.dumps({"question": row["question"], "answer": row["answer"],
                          "context": row["context"]}, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{row['question']}|{row['answer']}|{digest}"


def generate_pairs(contexts: int = 20, per_context: int = 5, chunk: int = 10,
                   limit: int = 0) -> None:
    if limit:
        contexts = min(contexts, limit)
    folder = data_dir("financial-qa", "generated")
    out, bad = folder / "pairs.jsonl", folder / "rejects.jsonl"
    template = prompt("financial-qa", "generate")
    config = replace(teacher_config(model=MODEL), concurrency=chunk)
    teacher = Teacher(config=config)
    kept = rejected = 0
    for start in range(0, contexts, chunk):
        size = min(chunk, contexts - start)
        completions = teacher.complete_many(
            [[{"role": "user", "content": template.format(k=per_context)}] for _ in range(size)],
            max_tokens=task_config("financial-qa")["generation"]["max_tokens"])
        for completion in completions:
            match = re.search(r"\{.*\}", completion.text or "", re.S)
            if not match:
                rejected += 1
                continue
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                rejected += 1
                continue
            context = payload.get("context")
            if not isinstance(context, dict) or len(context) < 4:
                rejected += 1
                continue
            numbers = flatten(context)
            if len(numbers) < 4:
                rejected += 1
                continue
            with out.open("a") as good, bad.open("a") as junk:
                for item in payload.get("items", []):
                    try:
                        answer = execute(numbers, item.get("operation") or {})
                    except Exception:
                        answer = None
                    record = {"context": context, "question": item.get("question"),
                              "answer": answer, "operation": item.get("operation")}
                    if answer is None or not record["question"]:
                        junk.write(json.dumps(record, ensure_ascii=False) + "\n")
                        rejected += 1
                        continue
                    good.write(json.dumps(record, ensure_ascii=False) + "\n")
                    kept += 1
        print(f"{min(start + size, contexts)}/{contexts} contexts | pairs {kept} | rejected {rejected}",
              flush=True)


def trace_hint(pair: dict) -> str:
    kind = (pair.get("operation") or {}).get("kind")
    question = pair.get("question", "").lower()
    if kind == "difference":
        if "absolute difference" in question:
            return "This is an absolute difference: report the positive absolute difference, not a percentage."
        return ("This is a signed difference: compute the first named value minus the second "
                "named value (or later minus earlier when the question says from one year to "
                "another), keep its sign, and do not convert it to a percentage.")
    if kind == "pct_change":
        return ("This is a percentage change: compute (later - earlier) / earlier * 100 and "
                "report the percentage value, keeping its sign. Do not copy rounded '% Change' "
                "values from the table; compute from the raw values.")
    if kind == "ratio":
        if "percent" in question or "percentage" in question:
            return ("This question asks for a percentage: multiply the ratio by 100 and report "
                    "the percentage value.")
        return "This is a ratio: report the decimal ratio, not a percentage."
    if kind == "max":
        return "Report the maximum value as a number, not the name of the quarter or item."
    if kind == "min":
        return "Report the minimum value as a number, not the name of the quarter or item."
    if kind in ("sum", "mean"):
        return "Report the numeric result, not a label."
    return ""


def generate_traces(chunk: int = 12, limit: int = 0) -> None:
    folder = data_dir("financial-qa", "generated")
    pairs = [json.loads(line) for line in (folder / "pairs.jsonl").read_text().splitlines()
             if line.strip()]
    out = folder / "traces.jsonl"
    done = set()
    if out.exists():
        done = {trace_key(json.loads(line)) for line in out.read_text().splitlines()
                if line.strip()}
    todo = []
    for pair in pairs:
        key = trace_key(pair)
        if key not in done:
            done.add(key)
            todo.append(pair)
    if limit:
        todo = todo[:limit]
    template = prompt("financial-qa", "trace")
    config = replace(teacher_config(model=MODEL), concurrency=chunk)
    teacher = Teacher(config=config)
    kept = 0
    for start in range(0, len(todo), chunk):
        batch = todo[start:start + chunk]
        contents = []
        for p in batch:
            content = template.format(question=p["question"],
                                      context=json.dumps(p["context"], ensure_ascii=False))
            hint = trace_hint(p)
            if hint:
                content += "\n\n" + hint
            contents.append(content)
        completions = teacher.complete_many(
            [[{"role": "user", "content": content}] for content in contents], max_tokens=600)
        if all(c.error for c in completions):
            raise SystemExit(f"financial-qa traces: all calls failed: {completions[0].error}")
        with out.open("a") as handle:
            for pair, completion in zip(batch, completions):
                text = completion.text or ""
                match = _THINK.search(text)
                answer = parse(text)
                if not match or not correct(pair["answer"], answer):
                    continue
                trace = " ".join(match.group(1).split())
                if len(trace.split()) > 90:
                    continue
                handle.write(json.dumps({
                    "key": trace_key(pair),
                    "question": pair["question"], "context": pair["context"],
                    "answer": pair["answer"], "trace": trace,
                }, ensure_ascii=False) + "\n")
                kept += 1
        print(f"{min(start + chunk, len(todo))}/{len(todo)} | accepted {kept}", flush=True)


def build_dataset(traces: bool = False) -> None:
    folder = data_dir("financial-qa", "generated")
    template = prompt("financial-qa", "student")
    window = task_config("financial-qa")["max_seq_length"]
    if traces:
        base = data_dir("financial-qa", "dataset")
        if not (base / "train.jsonl").exists() or not (base / "valid.jsonl").exists():
            raise SystemExit("financial-qa: build the dataset first (without --traces)")
        trace_by_user = {}
        for row in (json.loads(line) for line in
                    (folder / "traces.jsonl").read_text().splitlines() if line.strip()):
            user = template.format(question=row["question"],
                                   context=json.dumps(row["context"], ensure_ascii=False),
                                   function_block="")
            trace_by_user[user] = row["trace"]
        target = data_dir("financial-qa", "dataset-trace")
        for split in ("train", "valid"):
            base_rows = [json.loads(line) for line in
                         (base / f"{split}.jsonl").read_text().splitlines() if line.strip()]
            built, missing = [], 0
            for rec in base_rows:
                user = rec["messages"][0]["content"]
                trace = trace_by_user.get(user)
                if trace is None:
                    missing += 1
                    continue
                messages = [dict(m) for m in rec["messages"]]
                messages[1]["content"] = f"<think >\n{trace}\n</think >\n" + messages[1]["content"]
                if message_tokens(messages) > window:
                    raise SystemExit(f"financial-qa: trace row exceeds window {window}")
                built.append({"messages": messages})
            if missing:
                raise SystemExit(f"financial-qa: {missing} {split} rows have no trace")
            (target / f"{split}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in built))
            print(f"trace {split}: {len(built)}")
        return

    pairs = [json.loads(line) for line in (folder / "pairs.jsonl").read_text().splitlines()
             if line.strip()]
    split_path = folder / "split_keys.json"
    if split_path.exists():
        valid_keys = set(json.loads(split_path.read_text())["valid"])
    else:
        keys = sorted({context_key(pair) for pair in pairs})
        random.Random(0).shuffle(keys)
        cut = max(1, round(len(keys) * 0.05))
        valid_keys = set(keys[:cut])
        split_path.write_text(json.dumps({"valid": sorted(valid_keys)}, indent=2) + "\n")
    records = []
    for row in pairs:
        user = template.format(question=row["question"],
                               context=json.dumps(row["context"], ensure_ascii=False),
                               function_block="")
        answer = row["answer"]
        assistant = json.dumps({"answer": round(answer, 6) if isinstance(answer, float) else answer})
        records.append({"key": context_key(row), "messages": [
            {"role": "user", "content": user}, {"role": "assistant", "content": assistant}]})
    train = [r for r in records if r["key"] not in valid_keys]
    valid = [r for r in records if r["key"] in valid_keys]
    total_before = len(train) + len(valid)
    train = [r for r in train if message_tokens(r["messages"]) <= window]
    valid = [r for r in valid if message_tokens(r["messages"]) <= window]
    dropped = total_before - len(train) - len(valid)
    out = data_dir("financial-qa", "dataset")
    for name, subset in (("train", train), ("valid", valid)):
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n"
                    for r in subset))
    print(f"sft: train {len(train)} | valid {len(valid)} | dropped_window {dropped}")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pairs", "traces", "build", "all"), default="all")
    parser.add_argument("--contexts", type=int, default=20)
    parser.add_argument("--per-context", type=int, default=5)
    parser.add_argument("--traces", action="store_true")
    args = parser.parse_args()
    if args.stage in ("pairs", "all"):
        generate_pairs(args.contexts, args.per_context)
    if args.stage in ("traces", "all"):
        generate_traces()
    if args.stage in ("build", "all"):
        build_dataset(traces=args.traces)


if __name__ == "__main__":
    main()
