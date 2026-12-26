import re
import string
from collections import Counter


def normalize(text):
    text = text.lower()
    text = "".join(c for c in text if c not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(answer, golds):
    return int(any(normalize(answer) == normalize(g) for g in golds))


def strict_accuracy(answer, golds):
    return int(any(answer.strip() == g.strip() for g in golds))


def f1(answer, golds):
    a = normalize(answer).split()
    best = 0.0
    for gold in golds:
        g = normalize(gold).split()
        if not a or not g:
            score = float(a == g)
        elif (
            normalize(answer) in ("yes", "no", "noanswer")
            or normalize(gold) in ("yes", "no", "noanswer")
        ) and a != g:
            score = 0.0
        else:
            common = sum((Counter(a) & Counter(g)).values())
            score = 2 * common / (len(a) + len(g))
        best = max(best, score)
    return best


def critic_reward(initial, final, golds, critique, token_count=0):
    """Measure downstream accuracy using training labels."""
    before = exact_match(initial, golds)
    after = exact_match(final, golds)
    if not critique["valid"]:
        return -1.0
    stop = critique["action"] == "stop"
    return (
        float(after)
        + 0.5 * (after - before)
        + 0.15 * f1(final, golds)
        - 0.5 * float(before == 1 and after == 0)
        + (0.1 if stop and after else -0.2 if stop else -0.03)
        - 0.02 * min(token_count / 256, 2)
    )


def trajectory_reward(record, golds):
    """TRAIN labels score complete sampled trajectories; never enter model prompts."""
    before = bool(record["initial"]["valid"] and exact_match(record["initial"]["answer"], golds))
    after = bool(record["final"]["valid"] and exact_match(record["final"]["answer"], golds))
    base = 2.0 if after and not before else 1.0 if after else -3.0 if before else -0.3
    invalid = sum(not h["critique"]["valid"] for h in record["history"])
    unsafe = sum(
        bool(
            before
            and h.get("transition", {}).get("candidate", {}).get("valid")
            and not exact_match(h["transition"]["candidate"]["answer"], golds)
        )
        for h in record["history"]
    )
    cost = -0.1 * record["revisions"]
    return {
        "total": base + cost - 0.5 * invalid - 0.75 * unsafe,
        "outcome": base,
        "revision_cost": cost,
        "invalid_cost": -0.5 * invalid,
        "unsafe_cost": -0.75 * unsafe,
        "initial_correct": before,
        "final_correct": after,
        "corrected": not before and after,
        "regressed": before and not after,
    }
