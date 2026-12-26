"""Train and evaluate a multi-hop RAG critic."""

import argparse
import json

from .data import read_jsonl
from .dbpedia_build import build_snapshot
from .demo import demo
from .evaluate import evaluate, export
from .prepare import prepare
from .train import train


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive number")
    return value


def main():
    parser = argparse.ArgumentParser(prog="ragcritic", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Create splits and index from a ZIP or train.json")
    prep.add_argument("source")
    prep.add_argument("--output", default="data")
    db = commands.add_parser("dbpedia", help="Download and index the optional English snapshot")
    db.add_argument("--output", default="data/dbpedia")
    training = commands.add_parser("train", help="Run pilot GRPO or continue with trajectory GRPO")
    training.add_argument("--init", help="Start trajectory GRPO from this critic LoRA")
    training.add_argument(
        "--steps", type=positive, help="Question groups, default 16 or 2048 with --init"
    )
    evaluation = commands.add_parser("evaluate", help="Run a single method or a paired comparison")
    evaluation.add_argument(
        "--mode", choices=["rag", "critique", "rl", "compare"], default="compare"
    )
    evaluation.add_argument(
        "--split", choices=["tune", "confirmation", "test"], default="confirmation"
    )
    evaluation.add_argument("--adapter", nargs="+", help="Critic LoRA directories")
    evaluation.add_argument("--limit", type=positive)
    for sub in (training, evaluation):
        sub.add_argument("--output", required=True, help="New output directory")
    demo_parser = commands.add_parser("demo", help="Trace one question or run a scripted example")
    inputs = demo_parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--example", action="store_true")
    inputs.add_argument("--question")
    demo_parser.add_argument("--adapter", help="Critic LoRA directory")
    for sub in (training, evaluation, demo_parser):
        sub.add_argument("--data", default="data")
        sub.add_argument(
            "--models", default="models", help="Directory with qwen, llama and reranker"
        )
        sub.add_argument("--dbpedia", help="Optional local facts.sqlite")
        sub.add_argument("--no-reranker", action="store_true")
        sub.add_argument("--batch-size", type=positive, default=4)
        sub.add_argument("--seed", type=int, default=42)
        for role in ("answer", "critic", "reranker"):
            sub.add_argument(f"--{role}-device", default="cuda:0")
    csv = commands.add_parser("export", help="Export all predictions in template order")
    csv.add_argument("predictions")
    csv.add_argument("--template", default="data/sample_submission.csv")
    csv.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.source, args.output)
    elif args.command == "dbpedia":
        result = build_snapshot(args.output)
    elif args.command == "export":
        export(args.template, read_jsonl(args.predictions), args.output)
        result = args.output
    else:
        result = {"train": train, "evaluate": evaluate, "demo": demo}[args.command](args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
