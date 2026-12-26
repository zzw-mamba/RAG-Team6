"""Both evaluation and trajectory GRPO call the same two-round refinement loop."""

import time

from .advanced import answer_v2, critic_v2
from .data import public_example
from .guard import protected_revision
from .metrics import normalize
from .protocol import parse_answer, parse_critique


class RAGPipeline:
    def __init__(self, answer, retriever, critic=None, max_rounds=2):
        self.answer = answer
        self.retriever = retriever
        self.critic = critic
        self.max_rounds = max_rounds

    def initial(self, rows):
        states, prompts = [], []
        for raw in rows:
            row = public_example(raw)
            start = time.perf_counter()
            docs = self.retriever.retrieve(row["question"], row["ctxs"])
            states.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "documents": docs,
                    "retrieval_trace": dict(self.retriever.last_trace),
                    "seconds": time.perf_counter() - start,
                    "history": [],
                    "revisions": 0,
                    "stop_reason": "baseline",
                }
            )
            prompts.append(answer_v2(row["question"], docs))
        for state, result in zip(states, self.answer.generate(prompts), strict=True):
            parsed = parse_answer(result["text"])
            state.update(initial=parsed, final=parsed, initial_raw=result["text"])
            state["seconds"] += result["seconds"]
        return states

    def refine(self, initial):
        # The baseline remains unchanged even when several branches share it.
        states = [dict(s, history=[], revisions=0, final=s["initial"]) for s in initial]
        active = list(range(len(states)))
        seen = [{normalize(s["initial"]["answer"])} for s in states]
        for turn in range(1, self.max_rounds + 1):
            if not active:
                break
            prompts = [
                critic_v2(states[i]["question"], states[i]["documents"], states[i]["final"])
                for i in active
            ]
            feedback = self.critic.generate(prompts, max_new_tokens=384)
            revise, requests = [], []
            for i, result in zip(active, feedback, strict=True):
                state = states[i]
                docs = state["documents"]
                critique = parse_critique(result["text"], {str(d["id"]) for d in docs})
                state["seconds"] += result["seconds"]
                event = {
                    "round": turn,
                    "before": state["final"],
                    "critique": critique,
                    "critic_raw": result["text"],
                }
                state["history"].append(event)
                if not critique["valid"]:
                    state["stop_reason"] = "invalid_critique"
                elif critique["action"] == "stop":
                    state["stop_reason"] = "critic_stop"
                else:
                    start = time.perf_counter()
                    new_docs, trace = self.retriever.refresh(state["question"], docs, critique)
                    state["seconds"] += time.perf_counter() - start
                    event.update(documents_before=docs, retrieval=trace)
                    state["documents"] = new_docs
                    revise.append(i)
                    requests.append(
                        {
                            "question": state["question"],
                            "documents": new_docs,
                            "before": state["final"],
                            "critique": critique,
                        }
                    )
            changes = protected_revision(self.answer, requests)
            active = []
            for i, change in zip(revise, changes, strict=True):
                state = states[i]
                state["revisions"] += 1
                state["seconds"] += change["seconds"]
                state["history"][-1].update(after=change["final"], transition=change)
                state["final"] = change["final"]
                key = normalize(state["final"]["answer"])
                if not change["accepted"]:
                    state["stop_reason"] = change["gate"]
                elif key in seen[i]:
                    state["stop_reason"] = "unchanged_or_cycle"
                else:
                    seen[i].add(key)
                    state["stop_reason"] = "max_revisions"
                    active.append(i)
        return states
