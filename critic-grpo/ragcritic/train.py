"""On-policy group-relative updates of the Llama critic only."""

import json
import random
from contextlib import contextmanager
from pathlib import Path

from .data import public_example, question_hash, read_jsonl, write_json
from .metrics import critic_reward, trajectory_reward
from .models import load_models
from .pipeline import RAGPipeline
from .protocol import answer_messages, critic_messages, parse_answer, parse_critique

CRITIC_ID = "meta-llama/Llama-3.1-8B-Instruct"
GROUP_SIZE = 4
TEMPERATURE = 0.8


class Sampler:
    """Keep the exact sampled tokens for each active branch in each round."""

    def __init__(self, critic):
        self.critic = critic
        self.calls = []

    def generate(self, conversations, max_new_tokens=384):
        import torch

        g = self.critic
        g.model.eval()
        eos = g.model.generation_config.eos_token_id or g.tokenizer.eos_token_id
        stops = set(eos if isinstance(eos, list) else [eos])
        samples = []
        for offset in range(0, len(conversations), g.batch_size):
            prompts = [g.render(c) for c in conversations[offset : offset + g.batch_size]]
            batch = g.tokenizer(prompts, padding=True, return_tensors="pt").to(g.device)
            width = batch.input_ids.shape[1]
            if width > g.max_input:
                raise ValueError("Critic input exceeds the token budget")
            with torch.no_grad():
                ids = g.model.generate(
                    **batch,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    top_p=1.0,
                    top_k=0,
                    use_cache=True,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=g.tokenizer.pad_token_id,
                )
            for i, row in enumerate(ids[:, width:]):
                cut = next((j + 1 for j, t in enumerate(row.tolist()) if t in stops), len(row))
                response = row[:cut].detach()
                prompt = batch.input_ids[i][batch.attention_mask[i].bool()]
                samples.append(
                    {
                        "prompt": prompt,
                        "response": response,
                        "text": g.tokenizer.decode(response, skip_special_tokens=True),
                    }
                )
        self.calls.append(samples)
        return [{"text": s["text"], "seconds": 0.0} for s in samples]


def align_decisions(calls, records):
    """Match the samples of round two only to branches that actually continued."""
    decisions = []
    if len(calls) != max(len(r["history"]) for r in records):
        raise ValueError("Round count mismatch")
    for turn, samples in enumerate(calls):
        active = [i for i, r in enumerate(records) if len(r["history"]) > turn]
        for i, sample in zip(active, samples, strict=True):
            if sample["text"] != records[i]["history"][turn]["critic_raw"]:
                raise ValueError("Critic sample and trajectory differ")
            decisions.append((i, sample))
    return decisions


def pilot_group(row, answer, retriever, sampler):
    q = row["question"]
    docs = retriever.retrieve(q, public_example(row)["ctxs"])
    raw = answer.generate([answer_messages(q, docs)])[0]["text"]
    initial = parse_answer(raw)
    if not initial["valid"]:
        repair = [
            {
                "role": "system",
                "content": "Convert the supplied response into valid JSON with keys reasoning, answer, evidence_ids. Preserve its explicitly stated answer and facts exactly; only fix serialization. Do not solve the original question or invent an answer. If no explicit answer exists, use an empty answer string. Output JSON only.",
            },
            {"role": "user", "content": raw},
        ]
        initial = parse_answer(answer.generate([repair])[0]["text"])
        if not initial["valid"] or initial["answer"] not in raw:
            return None

    sampler.generate([critic_messages(q, docs, initial)] * GROUP_SIZE, max_new_tokens=320)
    samples = sampler.calls[0]
    ids = {str(d["id"]) for d in docs}
    critiques = [parse_critique(s["text"], ids) for s in samples]
    revise = [i for i, c in enumerate(critiques) if c["action"] == "revise"]
    finals = [initial] * GROUP_SIZE
    if revise:
        outputs = answer.generate([answer_messages(q, docs, initial, critiques[i]) for i in revise])
        for i, output in zip(revise, outputs, strict=True):
            parsed = parse_answer(output["text"])
            if parsed["valid"]:
                finals[i] = parsed
    rewards = [
        critic_reward(
            initial["answer"], final["answer"], row["answers"], critique, len(sample["response"])
        )
        for final, critique, sample in zip(finals, critiques, samples, strict=True)
    ]
    return list(enumerate(samples)), rewards


def trajectory_group(row, answer, retriever, sampler):
    pipeline = RAGPipeline(answer, retriever, sampler)
    baseline = pipeline.initial([row])
    records = pipeline.refine(baseline * GROUP_SIZE)
    rewards = [trajectory_reward(record, row["answers"])["total"] for record in records]
    return align_decisions(sampler.calls, records), rewards


def logprobs(model, sample):
    import torch

    response = sample["response"]
    ids = torch.cat([sample["prompt"], response])[None, :]
    # The last prompt position predicts the first generated token.
    out = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False,
        logits_to_keep=len(response) + 1,
    )
    logits = out.logits[0, :-1].float() / TEMPERATURE
    return logits.log_softmax(-1).gather(-1, response[:, None]).squeeze(-1)


@contextmanager
def reference_policy(model, pilot):
    if pilot:
        with model.disable_adapter():
            yield
    else:
        try:
            model.set_adapter("reference")
            yield
        finally:
            model.set_adapter("default")


def update(model, optimizer, decisions, rewards, pilot):
    """Normalize by group and then by the number of decisions in each branch."""
    from collections import Counter

    import torch

    values = torch.tensor(rewards, dtype=torch.float32, device=decisions[0][1]["prompt"].device)
    std = values.std(unbiased=False)
    if (std if pilot else values.max() - values.min()) <= 1e-6:
        return 0
    advantages = (values - values.mean()) / std.clamp_min(1e-4 if pilot else 1.0)
    counts = Counter(branch for branch, _ in decisions)
    model.eval()
    with torch.no_grad():
        old = [logprobs(model, sample) for _, sample in decisions]
        with reference_policy(model, pilot):
            reference = [logprobs(model, sample) for _, sample in decisions]
    epochs, beta = (2, 0.02) if pilot else (1, 0.05)
    if not pilot:
        model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for i, (branch, sample) in enumerate(decisions):
            current = logprobs(model, sample)
            ratio = (current - old[i]).exp()
            adv = advantages[branch]
            policy = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            delta = reference[i] - current
            kl = delta.exp() - delta - 1
            loss = (-policy + beta * kl).mean() / (len(rewards) * counts[branch])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite GRPO loss")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.eval()
    return epochs


def attach_critic(base, init=None):
    from peft import LoraConfig, PeftModel, get_peft_model

    if init:
        model = PeftModel.from_pretrained(base, init, is_trainable=True, local_files_only=True)
        model.load_adapter(
            init, adapter_name="reference", is_trainable=False, local_files_only=True
        )
        model.set_adapter("default")
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or not all("lora_" in n and ".default." in n for n in trainable):
        raise RuntimeError("Expected only critic LoRA parameters to be trainable")
    return model


def training_rows(folder, pilot, seed):
    source = folder / ("pilot_train.jsonl" if pilot else "train.jsonl")
    rows = list(read_jsonl(source))
    protected = {
        question_hash(row["question"])
        for name in ("tune", "confirmation", "test")
        if (path := folder / f"{name}.jsonl").exists()
        for row in read_jsonl(path)
    }
    keys = {question_hash(r["question"]) for r in rows}
    if (
        len(keys) != len(rows)
        or keys & protected
        or any(int(k[:16], 16) % 100 < 5 for k in keys)
        or not all(r.get("answers") for r in rows)
    ):
        raise ValueError("Invalid training labels, duplicate questions or overlap with evaluation")
    random.Random(seed).shuffle(rows)
    return rows


def train(args):
    import torch

    pilot = args.init is None
    if pilot and args.dbpedia:
        raise ValueError("Pilot training uses the training corpus alone. Omit --dbpedia.")
    steps = args.steps or (16 if pilot else 2048)
    interval = 4 if pilot else 256
    rows = training_rows(Path(args.data), pilot, args.seed)
    if steps > len(rows):
        raise ValueError(f"Only {len(rows)} training questions are available")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "config.json",
        {
            "stage": "pilot" if pilot else "trajectory",
            "seed": args.seed,
            "steps": steps,
            "batch_size": args.batch_size,
            "group_size": GROUP_SIZE,
            "temperature": TEMPERATURE,
            "dbpedia": bool(args.dbpedia),
            "reranker": not args.no_reranker,
            "init": Path(args.init).name if args.init else None,
        },
    )
    answer, retriever, critic = load_models(args, pilot=pilot)
    critic.model = model = attach_critic(critic.model, args.init)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-6, weight_decay=0.0)
    rollout = pilot_group if pilot else trajectory_group
    step = updates = 0
    with (out / "progress.jsonl").open("x", encoding="utf-8") as log:
        for row in rows[: steps + (max(8, steps // 4) if pilot else 0)]:
            group = rollout(row, answer, retriever, Sampler(critic))
            if group is None:
                continue
            decisions, rewards = group
            if not pilot:
                lr = 2e-6 * min((step + 1) / 32, 1.0) * (1 - 0.8 * step / 2047)
                optimizer.param_groups[0]["lr"] = lr
            updates += update(model, optimizer, decisions, rewards, pilot)
            step += 1
            line = json.dumps(
                {
                    "step": step,
                    "updates": updates,
                    "rewards": rewards,
                    "decisions": len(decisions),
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )
            print(line, file=log, flush=True)
            print(line, flush=True)
            if updates and (step % interval == 0 or step == steps):
                # Avoid recording a machine-specific base model path in adapter_config.json.
                model.peft_config["default"].base_model_name_or_path = CRITIC_ID
                model.save_pretrained(
                    out / f"step-{step:04d}",
                    selected_adapters=["default"],
                    safe_serialization=True,
                    save_embedding_layers=False,
                )
            if step == steps:
                break
    if step != steps or not updates:
        raise RuntimeError(f"Training incomplete ({step} groups, {updates} updates)")
    return {"steps": step, "optimizer_updates": updates}
