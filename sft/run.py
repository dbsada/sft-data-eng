"""Command-line entry point for all stages of the study.

    python -m sft.run generate --task financial-qa
    python -m sft.run build --task json-restructure --traces
    python -m sft.run train --task tool-calling --model smollm2-135m --seed 0
    python -m sft.run train --task tool-calling --model smollm2-135m --traces
    python -m sft.run eval --task tool-calling --model smollm2-135m --condition base
    python -m sft.run eval --task financial-qa --model qwen2.5-3b --condition trace8bit
    python -m sft.run eval-teacher --task tool-calling
    python -m sft.run eval-teacher --task financial-qa
    python -m sft.run quantize --model qwen2.5-3b --profile 8bit
    python -m sft.run measure
    python -m sft.run figures
"""

from __future__ import annotations

import argparse

from sft.config import QUANTIZATION_PROFILES, task_config
from sft.evaluate import CONDITIONS


def command_generate(args) -> None:
    gen = task_config(args.task)["generation"]
    chunk = args.chunk if args.chunk is not None else gen.get("chunk", 20)
    calls = args.calls if args.calls is not None else gen.get("calls")
    per_call = args.per_call if args.per_call is not None else gen.get("per_call")

    if args.task == "tool-calling":
        from sft.tasks.tool_calling import generate
        generate.build_schemas()
        generate.generate_calls(limit=args.limit, chunk=chunk)
        generate.generate_missing_action_requests(chunk=chunk, limit=args.limit)
        generate.build_dataset()
        generate.generate_traces(limit=args.limit, concurrency=chunk)
    elif args.task == "financial-qa":
        from sft.tasks.financial_qa import generate
        contexts = calls if calls is not None else gen["contexts"]
        per_context = per_call if per_call is not None else gen["per_context"]
        generate.generate_pairs(contexts=contexts, per_context=per_context, chunk=chunk,
                                limit=args.limit)
        generate.generate_traces(chunk=chunk, limit=args.limit)
    else:
        from sft.tasks.json_restructure import generate
        n_calls = calls if calls is not None else gen["calls"]
        if args.limit:
            n_calls = min(n_calls, args.limit)
        n_per = per_call if per_call is not None else gen["per_call"]
        kinds = [args.kind] if args.kind else gen.get("kinds", ["transform", "project"])
        for kind in kinds:
            generate.generate_pairs(calls=n_calls, per_call=n_per, chunk=chunk, kind=kind)
        generate.generate_traces(limit=args.limit or 0, chunk=chunk)


def command_eval_teacher(args) -> None:
    if args.task == "tool-calling":
        from sft.tasks.tool_calling import score
        score.evaluate_teacher(force=args.force)
    else:
        from sft.tasks.financial_qa import score
        score.evaluate_teacher(force=args.force, split=args.split)


def command_build(args) -> None:
    if args.task == "tool-calling":
        from sft.tasks.tool_calling import generate
    elif args.task == "financial-qa":
        from sft.tasks.financial_qa import generate
    else:
        from sft.tasks.json_restructure import generate
    generate.build_dataset(traces=args.traces)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sft", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="teacher writes generated data")
    p_gen.add_argument("--task", required=True, choices=("tool-calling", "financial-qa", "json-restructure"))
    p_gen.add_argument("--limit", type=int, default=0,
                       help="cap generated units/requests in each generate stage (0 = no cap)")
    p_gen.add_argument("--calls", type=int, default=None)
    p_gen.add_argument("--per-call", type=int, default=None)
    p_gen.add_argument("--chunk", type=int, default=None, help="defaults to config generation.chunk")
    p_gen.add_argument("--kind", choices=("transform", "project"), default=None,
                       help="json-restructure only; default generates every kind in config")
    p_gen.set_defaults(func=command_generate)

    p_teach = sub.add_parser("eval-teacher", help="evaluate the teacher on the task benchmark")
    p_teach.add_argument("--task", required=True, choices=("tool-calling", "financial-qa"))
    p_teach.add_argument("--force", action="store_true", help="overwrite existing teacher files")
    p_teach.add_argument("--split", default=None, help="benchmark split (financial-qa only)")
    p_teach.set_defaults(func=command_eval_teacher)

    p_build = sub.add_parser("build", help="assemble chat datasets from teacher outputs")
    p_build.add_argument("--task", required=True, choices=("tool-calling", "financial-qa", "json-restructure"))
    p_build.add_argument("--traces", action="store_true",
                         help="assemble dataset-trace instead of dataset")
    p_build.set_defaults(func=command_build)

    from sft.train import build_parser as train_parser
    p_train = sub.add_parser("train", help="LoRA fine-tuning of one student")
    train_parser(p_train)
    p_train.set_defaults(func=lambda args: __import__("sft.train", fromlist=["train"]).train(args))

    p_eval = sub.add_parser("eval", help="evaluate one student condition")
    p_eval.add_argument("--task", required=True, choices=("tool-calling", "financial-qa", "json-restructure"))
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--condition", required=True, choices=CONDITIONS)
    p_eval.add_argument("--seed", type=int, default=0)
    p_eval.add_argument("--limit", type=int, default=0)
    p_eval.add_argument("--no-reuse", action="store_true")
    p_eval.set_defaults(func=lambda args: __import__("sft.evaluate", fromlist=["evaluate"]).evaluate(
        args.task, args.model, args.condition, seed=args.seed, limit=args.limit,
        reuse=not args.no_reuse))

    p_quant = sub.add_parser("quantize", help="convert one student base to a quantization profile")
    p_quant.add_argument("--model", required=True)
    p_quant.add_argument("--profile", default="4bit", choices=QUANTIZATION_PROFILES)
    p_quant.add_argument("--force", action="store_true")
    p_quant.set_defaults(func=lambda args: __import__("sft.quantize", fromlist=["convert"]).convert(
        args.model, args.profile, args.force))

    p_measure = sub.add_parser("measure", help="measure size, memory and speed")
    p_measure.add_argument("--force", action="store_true")
    p_measure.set_defaults(func=lambda args: __import__("sft.quantize", fromlist=["measure_all"]).measure_all(args.force))

    p_fig = sub.add_parser("figures", help="generate report and slide figures from results")
    p_fig.add_argument("--task", choices=("tool-calling", "financial-qa", "json-restructure", "quantization"), default=None)
    p_fig.add_argument("--report-only", action="store_true")
    p_fig.add_argument("--slides-only", action="store_true")
    p_fig.set_defaults(func=command_figures)
    return parser


def command_figures(args) -> None:
    from sft import figures
    if not args.slides_only:
        figures.report_figures(args.task)
    if not args.report_only:
        figures.slides_figures()


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
