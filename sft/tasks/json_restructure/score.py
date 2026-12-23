"""Scoring and evaluation for the JSON restructuring task."""

from __future__ import annotations

import json
import re
from pathlib import Path

from collections import Counter

from sft.config import data_dir, hf_id, results_dir, task_config
from sft.tasks.json_restructure.audit import check_contract, paths
from sft.tasks.json_restructure.generate import parse_document, student_prompt


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _trip_row(triplet: dict, prediction, raw: str) -> dict:
    if raw == "exceeds context window":
        return {"id": triplet["id"], "parsed": False, "prediction": None,
                "contract_errors": ["exceeds context window"],
                "fields": 0.0, "exact": False, "raw": raw}
    parsed = prediction if isinstance(prediction, dict) else None
    gold = paths(triplet["output"])
    got = paths(parsed) if parsed is not None else Counter()
    matched = sum((gold & got).values())
    errors = (check_contract(parsed, triplet["contract"])[:1]
              if parsed is not None else ["unparsed"])
    return {
        "id": triplet["id"], "parsed": parsed is not None,
        "prediction": parsed, "contract_errors": errors,
        "fields": round(matched / max(1, sum(gold.values())), 4),
        "exact": bool(parsed is not None and not errors and got == gold),
        "raw": raw,
    }


def evaluate(model: str, label: str, adapter: str | None = None,
             model_path: str | None = None, limit: int = 0, reuse: bool = True) -> Path:
    from mlx_lm import batch_generate, load
    import mlx.core as mx
    from transformers import AutoTokenizer

    cfg = task_config("json-restructure")
    window = cfg["max_seq_length"]
    triplets = _load(data_dir("json-restructure") / "test.jsonl")
    if limit:
        triplets = triplets[:limit]
    path = results_dir("json-restructure", "evals") / f"{label}.jsonl"
    if reuse and path.exists():
        old = _load(path)
        if ([row.get("id") for row in old] == [triplet["id"] for triplet in triplets]
                and all("prediction" in row for row in old)):
            rows = [_trip_row(triplet, row.get("prediction"), row.get("raw", ""))
                    for triplet, row in zip(triplets, old)]
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            print(f"{label}: {sum(bool(row['exact']) for row in rows)}/{len(rows)} exact (cached) -> {path}")
            return path
    probe = AutoTokenizer.from_pretrained(hf_id(model))
    room = []
    outside = []
    for triplet in triplets:
        prompt_text = student_prompt(triplet["instruction"], triplet["contract"], triplet["input"])
        length = len(probe.apply_chat_template([{"role": "user", "content": prompt_text}],
                                               tokenize=True, add_generation_prompt=True,
                                               return_dict=False))
        if length <= window:
            room.append((triplet, prompt_text))
        else:
            outside.append(triplet)
    net, tok = load(model_path or hf_id(model), adapter_path=adapter)
    prompts = [tok.apply_chat_template([{"role": "user", "content": prompt_text}],
                                       tokenize=True, add_generation_prompt=True,
                                       return_dict=False)
               for _, prompt_text in room]
    texts = []
    batch = cfg["evaluation"]["batch_size"]
    for start in range(0, len(prompts), batch):
        texts += batch_generate(net, tok, prompts[start:start + batch],
                                max_tokens=cfg["evaluation"]["max_tokens"]).texts
        mx.clear_cache()
    by_id = {}
    for (triplet, _), text in zip(room, texts):
        by_id[triplet["id"]] = _trip_row(triplet, parse_document(text), (text or "")[:300])
    for triplet in outside:
        by_id[triplet["id"]] = _trip_row(triplet, None, "exceeds context window")
    out = [by_id[triplet["id"]] for triplet in triplets]
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out))
    print(f"{label}: {sum(bool(row['exact']) for row in out)}/{len(out)} exact -> {path}")
    return path
