"""Teacher-written JSON restructuring triplets, traces and chat datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import replace

from sft.config import TEACHER, data_dir, message_tokens, prompt, task_config, teacher_config
from sft.llm import Teacher
from sft.tasks.json_restructure.audit import audit, kind_of, paths

MODEL = TEACHER
_THINK = re.compile(r"<think\b[^>]*>(.*?)</think\s*>", re.S)


def context_key(triplet: dict) -> str:
    payload = json.dumps([triplet["input"], triplet["contract"]], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def teacher_messages(k: int, kind: str = "restructure") -> list[dict[str, str]]:
    level = prompt("json-restructure", f"kind_{kind}") if kind in ("transform", "project") else ""
    template = prompt("json-restructure", "generate")
    return [{"role": "user", "content": template.format(k=k, level_spec=level)}]


def student_prompt(instruction: str, contract, document) -> str:
    return prompt("json-restructure", "student").format(
        instruction=instruction, contract=json.dumps(contract, ensure_ascii=False),
        input=json.dumps(document, ensure_ascii=False))


def generate_pairs(calls: int = 30, per_call: int = 4, chunk: int = 6,
                   kind: str = "restructure") -> dict:
    folder = data_dir("json-restructure")
    folder.mkdir(parents=True, exist_ok=True)
    pairs_path, rejects_path = folder / "pairs.jsonl", folder / "rejects.jsonl"
    stats_path = folder / "generation.json"
    stats = {"calls": 0, "admitted": 0, "rejected": 0, "reasons": {},
             "prompt_tokens": 0, "completion_tokens": 0}
    seen: set[str] = set()
    next_number = 0
    if pairs_path.exists():
        for line in pairs_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                seen.add(context_key(row))
                stats["admitted"] += 1
                next_number = max(next_number, int(row["id"].split("-")[-1]) + 1)
    teacher = Teacher(config=replace(teacher_config(model=MODEL), concurrency=chunk))
    remaining = calls
    while remaining > 0:
        size = min(chunk, remaining)
        completions = teacher.complete_many(
            [teacher_messages(per_call, kind) for _ in range(size)],
            max_tokens=task_config("json-restructure")["generation"]["max_tokens"])
        stats["calls"] += size
        remaining -= size
        with pairs_path.open("a", encoding="utf-8") as good, \
                rejects_path.open("a", encoding="utf-8") as bad:
            for completion in completions:
                stats["prompt_tokens"] += completion.prompt_tokens
                stats["completion_tokens"] += completion.completion_tokens
                if completion.error:
                    stats["reasons"]["api_error"] = stats["reasons"].get("api_error", 0) + 1
                    stats["rejected"] += 1
                    continue
                match = re.search(r"\{.*\}", completion.text or "", re.S)
                try:
                    payload = json.loads(match.group(0)) if match else {}
                except json.JSONDecodeError:
                    payload = {}
                for triplet in payload.get("examples", []):
                    problem = audit(triplet) if isinstance(triplet, dict) else ["not_an_object"]
                    if not problem and kind in ("transform", "project") and kind_of(triplet) != kind:
                        problem = [f"kind_mismatch({kind_of(triplet)})"]
                    if isinstance(triplet, dict) and not problem and context_key(triplet) in seen:
                        problem = ["duplicate_payload"]
                    if problem:
                        stats["rejected"] += 1
                        reason = problem[0].split("(")[0].split(":")[0]
                        stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1
                        bad.write(json.dumps({"reason": problem[0],
                                              "triplet": triplet if isinstance(triplet, dict) else str(triplet)[:400]},
                                             ensure_ascii=False) + "\n")
                        continue
                    triplet["id"] = f"json-{next_number:06d}"
                    next_number += 1
                    triplet["kind"] = kind_of(triplet)
                    triplet["instruction"] = " ".join(triplet["instruction"].split())
                    good.write(json.dumps(triplet, ensure_ascii=False) + "\n")
                    seen.add(context_key(triplet))
                    stats["admitted"] += 1
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
        print(f"calls {stats['calls']}/{calls} | admitted {stats['admitted']} rejected {stats['rejected']}",
              flush=True)
    return stats


def parse_document(text: str):
    fence = re.search(r"```[a-zA-Z]*\s*(.*?)```", text, re.S)
    body = _THINK.sub("", fence.group(1) if fence else text)
    decoder = json.JSONDecoder()
    for index, char in enumerate(body):
        if char != "{":
            continue
        try:
            return decoder.raw_decode(body[index:])[0]
        except json.JSONDecodeError:
            continue
    return None


def generate_traces(limit: int = 0, chunk: int = 12) -> None:
    folder = data_dir("json-restructure")
    triplets = {row["id"]: row for row in
                (json.loads(line) for line in (folder / "pairs.jsonl").read_text().splitlines()
                 if line.strip())}
    out, rejects = folder / "traces.jsonl", folder / "traces.rejects.jsonl"
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    pending = [t for t in triplets.values() if t["id"] not in done]
    ids_path = data_dir("json-restructure") / "split_ids.json"
    if ids_path.exists():
        ids = json.loads(ids_path.read_text())
        wanted = set(ids.get("train", [])) | set(ids.get("valid", []))
        pending = [t for t in pending if t["id"] in wanted]
    if limit:
        pending = pending[:limit]
    template = prompt("json-restructure", "trace")
    teacher = Teacher(config=replace(teacher_config(model=MODEL), concurrency=chunk))
    kept = 0
    for start in range(0, len(pending), chunk):
        batch = pending[start:start + chunk]
        requests = [[{"role": "user", "content": template.format(
            instruction=t["instruction"], contract=json.dumps(t["contract"], ensure_ascii=False),
            input=json.dumps(t["input"], ensure_ascii=False))}] for t in batch]
        completions = teacher.complete_many(requests, max_tokens=1600)
        with out.open("a", encoding="utf-8") as good, rejects.open("a", encoding="utf-8") as bad:
            for triplet, completion in zip(batch, completions):
                text = completion.text or ""
                trace_match = _THINK.search(text)
                document = parse_document(text)
                gold = paths(triplet["output"])
                if not trace_match or not isinstance(document, dict):
                    bad.write(json.dumps({"id": triplet["id"], "reason": "no_trace_or_no_document",
                                          "raw": text[:200]}, ensure_ascii=False) + "\n")
                    continue
                if paths(document) != gold:
                    bad.write(json.dumps({"id": triplet["id"], "reason": "document_differs",
                                          "raw": json.dumps(document)[:300]}, ensure_ascii=False) + "\n")
                    continue
                trace = " ".join(trace_match.group(1).split())
                if len(trace.split()) > 90:
                    bad.write(json.dumps({"id": triplet["id"], "reason": "trace_too_long",
                                          "words": len(trace.split())}) + "\n")
                    continue
                good.write(json.dumps({"id": triplet["id"], "trace": trace}, ensure_ascii=False) + "\n")
                kept += 1
        print(f"  {min(start + chunk, len(pending))}/{len(pending)} | kept {kept}", flush=True)


def build_dataset(traces: bool = False, window: int | None = None) -> None:
    cfg = task_config("json-restructure")
    folder = data_dir("json-restructure")
    window = window or cfg["max_seq_length"]
    if traces:
        base = data_dir("json-restructure", "dataset")
        if not (base / "train.jsonl").exists() or not (base / "valid.jsonl").exists():
            raise SystemExit("json-restructure: build the dataset first (without --traces)")
        trace_by_id = {row["id"]: row["trace"] for row in
                       (json.loads(line) for line in
                        (folder / "traces.jsonl").read_text().splitlines() if line.strip())}
        trace_by_prompt = {}
        for row in (json.loads(line) for line in
                    (folder / "pairs.jsonl").read_text().splitlines() if line.strip()):
            if row["id"] in trace_by_id:
                prompt_text = student_prompt(row["instruction"], row["contract"], row["input"])
                trace_by_prompt[prompt_text] = trace_by_id[row["id"]]
        target = data_dir("json-restructure", "dataset-trace")
        for split in ("train", "valid"):
            base_rows = [json.loads(line) for line in
                         (base / f"{split}.jsonl").read_text().splitlines() if line.strip()]
            built, missing = [], 0
            for rec in base_rows:
                prompt_text = rec["messages"][0]["content"]
                trace = trace_by_prompt.get(prompt_text)
                if trace is None:
                    missing += 1
                    continue
                messages = [dict(m) for m in rec["messages"]]
                messages[1]["content"] = f"<think >\n{trace}\n</think >\n" + messages[1]["content"]
                if message_tokens(messages) > window:
                    raise SystemExit(f"json-restructure: trace row exceeds window {window}")
                built.append({"messages": messages})
            if missing:
                raise SystemExit(f"json-restructure: {missing} {split} rows have no trace")
            (target / f"{split}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in built))
            print(f"trace {split}: {len(built)}")
        return

    triplets = [json.loads(line) for line in (folder / "pairs.jsonl").read_text().splitlines()
                if line.strip()]
    for triplet in triplets:
        triplet["kind"] = kind_of(triplet)
    triplets = [t for t in triplets if t["kind"] in ("transform", "project")]
    by_kind = {}
    for t in triplets:
        by_kind.setdefault(t["kind"], []).append(t)
    for rows in by_kind.values():
        rows.sort(key=context_key)
    test, valid_ids, train = [], set(), []
    for kind, rows in sorted(by_kind.items()):
        test += rows[:120]
        remaining = len(rows) - 120
        valid_end = 120 + max(1, round(remaining * 0.05))
        valid_ids |= {r["id"] for r in rows[120:valid_end]}
        train += rows[valid_end:]
    (folder / "test.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in test))
    (folder / "split_ids.json").write_text(json.dumps({
        "train": [t["id"] for t in train],
        "valid": [t["id"] for t in triplets if t["id"] in valid_ids],
        "test": [t["id"] for t in test],
    }, indent=1))
    train_records, valid_records, dropped = [], [], 0
    for triplet in train + [t for t in triplets if t["id"] in valid_ids]:
        prompt_text = student_prompt(triplet["instruction"], triplet["contract"], triplet["input"])
        assistant = json.dumps(triplet["output"], ensure_ascii=False)
        payload = {"messages": [{"role": "user", "content": prompt_text},
                                {"role": "assistant", "content": assistant}]}
        if message_tokens(payload["messages"]) > window:
            dropped += 1
            continue
        (valid_records if triplet["id"] in valid_ids else train_records).append(payload)
    out = data_dir("json-restructure", "dataset")
    (out / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_records))
    (out / "valid.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in valid_records))
    print(json.dumps({"triplets": len(triplets), "by_kind": dict(Counter(t["kind"] for t in triplets)),
                      "test": len(test), "train": len(train_records), "valid": len(valid_records),
                      "dropped_window": dropped}, indent=2))

def main() -> None:
    cfg = task_config("json-restructure")["generation"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pairs", "traces", "build", "all"), default="all")
    parser.add_argument("--calls", type=int, default=None)
    parser.add_argument("--per-call", type=int, default=None)
    parser.add_argument("--kind", choices=("transform", "project"), default=None)
    parser.add_argument("--traces", action="store_true")
    args = parser.parse_args()
    calls = args.calls if args.calls is not None else cfg["calls"]
    per_call = args.per_call if args.per_call is not None else cfg["per_call"]
    kinds = [args.kind] if args.kind else cfg.get("kinds", ["transform", "project"])
    if args.stage in ("pairs", "all"):
        for kind in kinds:
            generate_pairs(calls, per_call, chunk=cfg.get("chunk", 6), kind=kind)
    if args.stage in ("traces", "all"):
        generate_traces(chunk=cfg.get("chunk", 6))
    if args.stage in ("build", "all"):
        build_dataset(traces=args.traces)


if __name__ == "__main__":
    main()
