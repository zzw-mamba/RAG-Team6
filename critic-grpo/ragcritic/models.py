import time


class HFGenerator:
    def __init__(self, path, device="cuda:0", batch_size=4, max_input=7168):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.path, self.device, self.batch_size, self.max_input = (
            path,
            device,
            batch_size,
            max_input,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
            device_map={"": device},
        )
        self.model.requires_grad_(False).eval()

    def render(self, messages):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate(self, conversations, max_new_tokens=384):
        results = []
        for start in range(0, len(conversations), self.batch_size):
            convs = conversations[start : start + self.batch_size]
            texts = [self.render(c) for c in convs]
            encoded = self.tokenizer(texts, padding=True, return_tensors="pt", truncation=False).to(
                self.device
            )
            if encoded.input_ids.shape[1] > self.max_input:
                raise ValueError(
                    f"Prompt has {encoded.input_ids.shape[1]} tokens; budget {self.max_input}; evidence will not be silently truncated"
                )
            if self.device.startswith("cuda"):
                self.torch.cuda.synchronize(self.device)
            begin = time.perf_counter()
            with self.torch.inference_mode():
                seq = self.model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    do_sample=False,
                )
            if self.device.startswith("cuda"):
                self.torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - begin
            for row in seq[:, encoded.input_ids.shape[1] :]:
                results.append(
                    {
                        "text": self.tokenizer.decode(row, skip_special_tokens=True),
                        "tokens": int((row != self.tokenizer.pad_token_id).sum()),
                        "seconds": elapsed / len(convs),
                    }
                )
        return results


def load_models(args, *, pilot=False, with_critic=True):
    """Only the critic can receive an adapter. All base weights are frozen."""
    from pathlib import Path

    import torch

    from .evidence_retrieval import EvidenceRetriever
    from .retrieval import Retriever

    torch.manual_seed(args.seed)
    root = Path(args.models)
    corpus = Path(args.data) / "corpus.sqlite"
    if not corpus.is_file():
        raise FileNotFoundError("Run prepare first or pass --data with a prepared directory")
    answer = HFGenerator(str(root / "qwen"), args.answer_device, batch_size=args.batch_size)
    critic = (
        HFGenerator(str(root / "llama"), args.critic_device, batch_size=args.batch_size)
        if with_critic
        else None
    )
    config = {
        "corpus": corpus,
        "query_model": answer,
        "device": args.reranker_device,
        "reranker": None if args.no_reranker else str(root / "reranker"),
    }
    if pilot:
        return answer, Retriever(**config), critic
    return answer, EvidenceRetriever(encyclopedia=args.dbpedia, **config), critic
