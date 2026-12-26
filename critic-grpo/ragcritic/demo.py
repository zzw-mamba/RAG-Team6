"""A scripted tutorial for CPU and a local-model demo use the same pipeline."""

import json

from .evidence_retrieval import EvidenceRetriever
from .models import load_models
from .pipeline import RAGPipeline


class Scripted:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def generate(self, prompts, **kwargs):
        return [{"text": json.dumps(next(self.responses)), "seconds": 0.0} for _ in prompts]


def example():
    row = {
        "id": "example",
        "question": "Where was the director of Blue Lantern born?",
        "ctxs": [
            {"id": "1", "title": "Blue Lantern", "text": "Mira Vale directed Blue Lantern."},
            {
                "id": "2",
                "title": "Mira Vale",
                "text": "Mira Vale was born in Northport and lives in Eastbay.",
            },
        ],
    }
    answer = Scripted(
        {"answer": "Eastbay", "evidence_ids": ["2"]},
        {"answer": "Northport", "evidence_ids": ["1", "2"]},
        {"choice": "B", "reason": "Eastbay is the residence."},
    )
    critic = Scripted(
        {
            "action": "revise",
            "feedback": "Distinguish birthplace from residence.",
            "evidence_ids": ["2"],
            "suggested_answer": "Northport",
        },
        {
            "action": "stop",
            "feedback": "Both relations are supported.",
            "evidence_ids": ["1", "2"],
            "suggested_answer": "",
        },
    )
    return row, RAGPipeline(answer, EvidenceRetriever(), critic)


def demo(args):
    if args.example:
        print("Scripted example using synthetic documents and responses")
        row, pipe = example()
    else:
        from .evaluate import attach_adapters

        row = {"id": "demo", "question": args.question, "ctxs": []}
        answer, retriever, critic = load_models(args)
        if args.adapter:
            attach_adapters(critic, {"critic": args.adapter})
        pipe = RAGPipeline(answer, retriever, critic)
    initial = pipe.initial([row])
    print(row["question"])
    for d in initial[0]["documents"]:
        print(f"[{d['id']}] {d.get('title', '')}  {d['text']}")
    print("Initial answer", initial[0]["initial"]["answer"])
    record = pipe.refine(initial)[0]
    for event in record["history"]:
        review = event["critique"]
        print("Round", event["round"], review["action"], review["feedback"])
        if "transition" in event:
            change = event["transition"]
            print("Candidate", change["candidate"]["answer"], change["gate"])
    return {"final": record["final"]["answer"], "stop_reason": record["stop_reason"]}
