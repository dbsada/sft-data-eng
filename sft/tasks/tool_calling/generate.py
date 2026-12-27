"""Teacher-written data and the trace arm for function calling (BFCL dialect).

Stages:
  schemas   deterministic synthetic function definitions (train and held-out families)
  calls     teacher writes realistic requests and calls; validator checks shape and grounding
  dataset   positives + hard/easy negatives split deterministically into train/valid
  traces    teacher writes reasoning for existing records; trace arm keeps the same ids/split
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import replace

from sft.config import TEACHER, data_dir, message_tokens, prompt, task_config, teacher_config
from sft.llm import Teacher
from sft.tasks.tool_calling import schemas
from sft.tasks.tool_calling.score import parse
from sft.tasks.tool_calling.validate import norm, validate_with_request

MODEL = TEACHER
MIN_WORDS = 15
MAX_WORDS = 90
TRACE_BATCH = 20
_THINK = re.compile(r"<think\b[^>]*>(.*?)</think\s*>", re.S)


def _cfg() -> dict:
    return task_config("tool-calling")["generation"]


def _read(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append(path, rows) -> None:
    with path.open("a") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_schemas() -> None:
    cfg = _cfg()
    folder = data_dir("tool-calling", "schemas")
    all_schemas = schemas.synthetic_schemas(cfg["per_template"])
    train_schemas, eval_schemas = schemas.split_by_family(all_schemas, tuple(cfg["eval_families"]))
    for name, rows in (("train.jsonl", train_schemas), ("eval.jsonl", eval_schemas)):
        (folder / name).write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in rows) + "\n")
    print(f"{len(all_schemas)} schemas | train {len(train_schemas)} | held out {len(eval_schemas)}")


def _done_ids(path) -> set[str]:
    return {r["id"] for r in _read(path)}


def generate_calls(limit: int = 0, chunk: int = 20) -> dict:
    cfg = _cfg()
    folder = data_dir("tool-calling", "dataset")
    accepted_path, rejects_path = folder / "generated.jsonl", folder / "rejects.jsonl"
    train_schemas, _ = schemas.split_by_family(
        schemas.synthetic_schemas(cfg["per_template"]), tuple(cfg["eval_families"]))
    done = _done_ids(accepted_path)
    pending = [(s, i) for s in train_schemas for i in range(cfg["examples"])
               if f"{s['name']}#{i}" not in done]
    if limit:
        pending = pending[:limit]
    stats = {"pending": len(pending), "accepted": 0, "failed": 0}
    if not pending:
        return stats

    config = replace(teacher_config(model=MODEL), concurrency=max(chunk, 1))
    teacher = Teacher(config=config, timeout=120)
    with accepted_path.open("a") as good, rejects_path.open("a") as bad:
        for start in range(0, len(pending), chunk):
            batch = pending[start:start + chunk]
            system = prompt("tool-calling", "generate")
            completions = teacher.complete_many(
                [[{"role": "system", "content": system},
                  {"role": "user", "content": "Function:\n"
                   + json.dumps(schemas.public(schema), ensure_ascii=False)}]
                 for schema, _ in batch], max_tokens=cfg["max_tokens"])
            for (schema, index), completion in zip(batch, completions):
                item_id = f"{schema['name']}#{index}"
                if completion.error:
                    continue
                payload = parse(completion.text) or {}
                request, call = payload.get("request"), payload.get("call")
                if not isinstance(request, str) or not isinstance(call, dict):
                    stats["failed"] += 1
                    bad.write(json.dumps({"id": item_id, "kind": "unparsable",
                                          "raw": completion.text[:300]}, ensure_ascii=False) + "\n")
                    continue
                report = validate_with_request(schema, call, request)
                if not report.passed:
                    stats["failed"] += 1
                    bad.write(json.dumps({"id": item_id, "kind": "invalid",
                                          "detail": report.error, "call": call,
                                          "request": request}, ensure_ascii=False) + "\n")
                    continue
                good.write(json.dumps({"id": item_id, "schema": schema["name"],
                                       "family": schema["family"], "request": request,
                                       "call": call}, ensure_ascii=False) + "\n")
                stats["accepted"] += 1
            good.flush(); bad.flush()
            print(f"  {min(start + chunk, len(pending))}/{len(pending)} | accepted {stats['accepted']} failed {stats['failed']}", flush=True)
    return stats


def generate_missing_action_requests(chunk: int = 20, limit: int = 0) -> int:
    cfg = _cfg()
    folder = data_dir("tool-calling", "dataset")
    requests_path = folder / "negative_requests.jsonl"
    have = _done_ids(requests_path)
    all_schemas = schemas.synthetic_schemas(cfg["per_template"])
    train_schemas, _ = schemas.split_by_family(all_schemas, tuple(cfg["eval_families"]))
    missing_schemas = schemas.missing_action_schemas()
    primary = {}
    for schema in train_schemas:
        primary.setdefault(schema["family"], schema)
    pending = [(fam, missing, i) for fam, missing in missing_schemas.items()
               if fam in primary for i in range(cfg["negative_per_family"])
               if f"{fam}#{i}" not in have]
    if limit:
        pending = pending[:limit]
    made = 0
    if not pending:
        return made
    config = replace(teacher_config(model=MODEL), concurrency=max(chunk, 1))
    teacher = Teacher(config=config, timeout=120)
    system = prompt("tool-calling", "missing_action_request")
    with requests_path.open("a") as handle:
        for start in range(0, len(pending), chunk):
            batch = pending[start:start + chunk]
            completions = teacher.complete_many(
                [[{"role": "system", "content": system},
                  {"role": "user", "content": "Function:\n"
                   + json.dumps(schemas.public(missing), ensure_ascii=False)}]
                 for _, missing, _ in batch], max_tokens=300)
            for (fam, missing, index), completion in zip(batch, completions):
                if completion.error:
                    continue
                payload = parse(completion.text) or {}
                request = payload.get("request")
                if not isinstance(request, str) or len(request) < 15:
                    continue
                handle.write(json.dumps({"id": f"{fam}#{index}", "family": fam,
                                         "missing_action": missing["name"], "request": request},
                                        ensure_ascii=False) + "\n")
                made += 1
            handle.flush()
            print(f"  {min(start + chunk, len(pending))}/{len(pending)} requests", flush=True)
    return made


def _base_splits() -> tuple[list[dict], list[dict], int]:
    cfg = _cfg()
    folder = data_dir("tool-calling", "dataset")
    all_schemas = schemas.synthetic_schemas(cfg["per_template"])
    train_schemas, _ = schemas.split_by_family(all_schemas, tuple(cfg["eval_families"]))
    by_name = {s["name"]: s for s in all_schemas}
    rows = _read(folder / "generated.jsonl")
    seen, unique = set(), []
    for row in rows:
        key = (row["schema"], norm(row["request"]))
        if key not in seen:
            seen.add(key)
            unique.append(row)

    rng = random.Random(0)
    student_system = prompt("tool-calling", "student")

    def decoys(schema_name, count):
        family = by_name[schema_name]["family"]
        pool = [schemas.public(s) for s in all_schemas
                if s["family"] != family and s["family"] not in cfg["eval_families"]]
        return rng.sample(pool, min(count, len(pool)))

    positives = []
    for index, row in enumerate(unique):
        target = schemas.public(by_name[row["schema"]])
        offered = [target] if index % 2 == 0 else [target] + decoys(row["schema"], cfg["decoy_count"])
        rng.shuffle(offered)
        positives.append({"id": row["id"], "messages": [
            {"role": "system", "content": student_system},
            {"role": "user", "content": "Available functions:\n"
             + json.dumps(offered, ensure_ascii=False)
             + f"\n\nUser request: {row['request']}"},
            {"role": "assistant", "content": json.dumps(row["call"], ensure_ascii=False)},
        ]})

    primary = {}
    for schema in train_schemas:
        primary.setdefault(schema["family"], schema)
    hard = _read(folder / "negative_requests.jsonl")
    rng2 = random.Random(1)
    negatives = []
    for row in hard:
        family = row["family"]
        others = [schemas.public(s) for f, s in primary.items()
                  if f != family and f not in cfg["eval_families"]]
        offered = [schemas.public(primary[family])] + rng2.sample(others, min(2, len(others)))
        assert row["missing_action"] not in {o["name"] for o in offered}
        rng2.shuffle(offered)
        negatives.append({"id": row["id"] + "#hard", "messages": [
            {"role": "system", "content": student_system},
            {"role": "user", "content": "Available functions:\n"
             + json.dumps(offered, ensure_ascii=False)
             + f"\n\nUser request: {row['request']}"},
            {"role": "assistant", "content": '{"name": null, "arguments": {}}'},
        ]})

    easy = []
    for row in unique[::4]:
        offered = decoys(row["schema"], 4)
        easy.append({"id": row["id"] + "#neg", "messages": [
            {"role": "system", "content": student_system},
            {"role": "user", "content": "Available functions:\n"
             + json.dumps(offered, ensure_ascii=False)
             + f"\n\nUser request: {row['request']}"},
            {"role": "assistant", "content": '{"name": null, "arguments": {}}'},
        ]})
    negatives += easy

    everything = positives + negatives
    window = task_config("tool-calling")["max_seq_length"]
    kept = [row for row in everything if message_tokens(row["messages"]) <= window]
    dropped = len(everything) - len(kept)
    everything = kept
    random.Random(0).shuffle(everything)
    cut = max(1, round(len(everything) * 0.05))
    valid, train = everything[:cut], everything[cut:]
    return train, valid, dropped


def build_dataset(traces: bool = False) -> None:
    source = data_dir("tool-calling", "dataset")
    window = task_config("tool-calling")["max_seq_length"]
    if traces:
        train_path, valid_path = source / "train.jsonl", source / "valid.jsonl"
        if not train_path.exists() or not valid_path.exists():
            raise SystemExit("tool-calling: build the dataset first (without --traces)")
        source_rows = {split: _read(source / f"{split}.jsonl")
                       for split in ("train", "valid")}
        trace_map = {row["id"]: row["trace"] for row in _read(source / "traces.jsonl")}
        missing = [row["id"] for rows in source_rows.values() for row in rows
                   if row["id"] not in trace_map]
        if missing:
            raise SystemExit(f"tool-calling: {len(missing)} dataset rows have no trace")
        target = data_dir("tool-calling", "dataset-trace")
        for split, rows in source_rows.items():
            built = []
            for row in rows:
                messages = [dict(m) for m in row["messages"]]
                messages[2]["content"] = (
                    f"<think >\n{trace_map[row['id']]}\n</think >\n{messages[2]['content']}"
                )
                if message_tokens(messages) > window:
                    raise SystemExit(f"tool-calling: trace row {row['id']} exceeds window {window}")
                built.append({"id": row["id"], "messages": messages})
            (target / f"{split}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in built))
            print(f"{split}.jsonl: {len(built)}")
        print("traces: same rows/split as dataset")
        return
    train, valid, dropped = _base_splits()
    for name, subset in (("train.jsonl", train), ("valid.jsonl", valid)):
        (source / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in subset) + "\n")
        print(f"{name}: {len(subset)}")
    (data_dir("tool-calling") / "split_ids.json").write_text(json.dumps({
        "train": [r["id"] for r in train],
        "valid": [r["id"] for r in valid],
    }, indent=1) + "\n")
    print(f"dropped_window: {dropped}")

# ---- trace arm -------------------------------------------------------------

def _records() -> dict[str, dict]:
    folder = data_dir("tool-calling", "dataset")
    out = {}
    for split in ("train", "valid"):
        for row in _read(folder / f"{split}.jsonl"):
            out[row["id"]] = row
    return out


def _trace_prompt(record: dict, max_words: int = MAX_WORDS):
    system, user, answer = record["messages"]
    return [
        {"role": "system", "content": prompt("tool-calling", "trace") + f"\nAt most {max_words} words inside the block."},
        {"role": "user", "content": user["content"] + "\n\nCorrect answer:\n" + answer["content"]},
    ]


def _trace_from(text: str, answer: str):
    match = _THINK.search(text or "")
    trace = " ".join((match.group(1) if match else text or "").split())
    if not trace:
        return None, "empty"
    words = len(trace.split())
    if words < MIN_WORDS:
        return None, f"too short ({words} words)"
    if words > MAX_WORDS:
        return None, f"too long ({words} words)"
    if answer.strip() in trace or re.search(r'"(name|arguments)"\s*:', trace):
        return None, "answer leaked into the trace"
    return trace, None


def generate_traces(limit: int = 0, concurrency: int = 16) -> dict:
    path = data_dir("tool-calling", "dataset") / "traces.jsonl"
    have = _done_ids(path)
    everything = _records()
    pending = [(rid, row) for rid, row in sorted(everything.items())
               if rid not in have]
    if limit:
        pending = pending[:limit]
    stats = {"pending": len(pending), "kept": 0, "rejected": 0}
    if not pending:
        return stats
    config = replace(teacher_config(model=MODEL), concurrency=concurrency)
    teacher = Teacher(config=config, timeout=120)
    rejects = path.parent / "trace_rejects.jsonl"
    for start in range(0, len(pending), TRACE_BATCH):
        batch = pending[start:start + TRACE_BATCH]
        completions = teacher.complete_many([_trace_prompt(row) for _, row in batch], max_tokens=400)
        kept, bad = [], []
        for (rid, row), completion in zip(batch, completions):
            if completion.error:
                bad.append({"id": rid, "reason": completion.error[:200]})
                continue
            trace, reason = _trace_from(completion.text, row["messages"][2]["content"])
            if trace is None:
                bad.append({"id": rid, "reason": reason, "raw": completion.text[:400]})
                continue
            kept.append({"id": rid, "trace": trace})
        _append(path, kept); _append(rejects, bad)
        stats["kept"] += len(kept); stats["rejected"] += len(bad)
        print(f"  {stats['kept'] + stats['rejected']}/{len(pending)} | kept {stats['kept']} rejected {stats['rejected']}", flush=True)
    return stats


