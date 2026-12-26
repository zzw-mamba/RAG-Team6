"""Paired evaluation with one shared set of retrieved documents and initial answers."""

import csv
import json
import re
from contextlib import ExitStack
from pathlib import Path

from .advanced import answer_v2
from .data import read_jsonl, write_json
from .metrics import exact_match, f1, strict_accuracy
from .models import load_models
from .pipeline import RAGPipeline
from .protocol import parse_answer


def summarize(rows, results):
    n = len(results)
    metrics = {
        "n": n,
        "valid_final": sum(r["final"]["valid"] for r in results),
        "mean_revisions": sum(r["revisions"] for r in results) / n,
        "mean_inference_seconds": sum(r["seconds"] for r in results) / n,
    }
    if not all(row.get("answers") for row in rows):
        return metrics
    before = after = strict = corrected = regressed = 0
    score = 0.0
    for row, r in zip(rows, results, strict=True):
        golds = row["answers"]
        initial, final = r["initial"], r["final"]
        old = initial["valid"] and exact_match(initial["answer"], golds)
        new = final["valid"] and exact_match(final["answer"], golds)
        before += old
        after += new
        corrected += new and not old
        regressed += old and not new
        if final["valid"]:
            strict += strict_accuracy(final["answer"], golds)
            score += f1(final["answer"], golds)
    return dict(
        metrics,
        initial_em=before / n,
        em=after / n,
        strict=strict / n,
        f1=score / n,
        corrected=corrected,
        regressed=regressed,
    )


def usable(parsed):
    value = parsed.get("answer")
    return bool(
        parsed.get("valid")
        and isinstance(value, str)
        and value.strip()
        and "\n" not in value
        and "\r" not in value
    )


def prepare_export(record, answer):
    """Keep raw predictions intact. Only test export may retry malformed answers."""
    if usable(record["final"]):
        return
    raw = record["final"].get("raw", "")
    # Remove an invalid JSON escape before an apostrophe, preserving escaped backslashes.
    fixed = re.sub(r"(?<!\\)((?:\\\\)*)\\'", r"\1'", raw)
    parsed = parse_answer(fixed)
    if fixed != raw and usable(parsed):
        record["export_final"] = parsed
        return
    prompt = answer_v2(record["question"], record["documents"])
    prompt.append(
        {
            "role": "user",
            "content": "Return one valid JSON object with a nonempty, single-line answer string. Keep reasoning under 50 words. Answer the original question using the evidence.",
        }
    )
    record["export_retries"] = []
    for budget in (768, 1024):
        text = answer.generate([prompt], max_new_tokens=budget)[0]["text"]
        record["export_retries"].append(text)
        parsed = parse_answer(text)
        if usable(parsed):
            record["export_final"] = parsed
            break


def export(template, predictions, output):
    with open(template, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "answer"]:
            raise ValueError("Expected an id,answer template")
        ids = [r["id"] for r in reader]
    answers = {}
    for r in predictions:
        key = str(r["id"])
        parsed = r.get("export_final", r["final"])
        if key in answers:
            raise ValueError(f"Duplicate prediction for {key}")
        if not usable(parsed):
            raise ValueError(f"Invalid final answer for {key}")
        answers[key] = parsed["answer"]
    if not ids or len(set(ids)) != len(ids) or set(ids) != answers.keys():
        raise ValueError("ID coverage mismatch")
    with open(output, "x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "answer"])
        writer.writerows((key, answers[key]) for key in ids)


def attach_adapters(critic, adapters):
    if not adapters:
        return
    from peft import PeftModel

    for index, (name, path) in enumerate(adapters.items()):
        if index == 0:
            critic.model = PeftModel.from_pretrained(
                critic.model, path, adapter_name=name, local_files_only=True
            )
        else:
            critic.model.load_adapter(path, adapter_name=name, local_files_only=True)
    critic.model.requires_grad_(False).eval()


def compare_batch(pipe, rows, mode, adapters):
    initial = pipe.initial(rows)
    if mode in ("rag", "compare"):
        yield "rag", initial
    if mode in ("critique", "compare"):
        if adapters:
            with pipe.critic.model.disable_adapter():
                yield "critique", pipe.refine(initial)
        else:
            yield "critique", pipe.refine(initial)
    for name in adapters:
        pipe.critic.model.set_adapter(name)
        pipe.critic.model.requires_grad_(False).eval()
        yield name, pipe.refine(initial)


def select(metrics, names):
    # Stable ordering gives the earliest step precedence in an exact tie.
    return min(
        names,
        key=lambda name: (
            -metrics[name]["em"],
            metrics[name]["regressed"],
            metrics[name]["mean_revisions"],
            name,
        ),
    )


def evaluate(args):
    data, out = Path(args.data), Path(args.output)
    rows = list(read_jsonl(data / f"{args.split}.jsonl"))[: args.limit]
    if not rows or len({str(r["id"]) for r in rows}) != len(rows):
        raise ValueError("Expected questions with unique IDs")
    paths = args.adapter or []
    adapters = {Path(path).name: path for path in paths}
    if len(adapters) != len(paths) or any(
        not name or "." in name or name in ("rag", "critique") for name in adapters
    ):
        raise ValueError("Use distinct adapter folder names such as step-0012")
    if (args.mode in ("rag", "critique") and paths) or (args.mode == "rl" and len(paths) != 1):
        raise ValueError("Use one adapter for rl, none for rag or critique, any number for compare")
    out.mkdir(parents=True, exist_ok=False)
    answer, retriever, critic = load_models(args, with_critic=args.mode != "rag")
    attach_adapters(critic, adapters)
    pipe = RAGPipeline(answer, retriever, critic)
    summaries, files = {}, {}
    with ExitStack() as stack:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            for name, records in compare_batch(pipe, batch, args.mode, adapters):
                if name not in files:
                    files[name] = stack.enter_context(
                        (out / f"{name}.jsonl").open("x", encoding="utf-8")
                    )
                    summaries[name] = []
                for record in records:
                    if args.split == "test":
                        prepare_export(record, answer)
                    print(json.dumps(record, ensure_ascii=False), file=files[name])
                    summaries[name].append(
                        {k: record[k] for k in ("initial", "final", "seconds", "revisions")}
                    )
            print(f"Completed {start + len(batch)}/{len(rows)}", flush=True)
    metrics = {name: summarize(rows, results) for name, results in summaries.items()}
    report = {
        "split": args.split,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "dbpedia": bool(args.dbpedia),
        "reranker": not args.no_reranker,
        "metrics": metrics,
    }
    if args.split == "tune" and adapters and args.limit is None:
        report["selected_adapter"] = select(metrics, adapters)
    write_json(out / "metrics.json", report)
    return report
