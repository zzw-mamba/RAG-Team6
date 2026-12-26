"""No model downloads. Exercise real PEFT updates with a tiny random Llama."""

from types import SimpleNamespace

import pytest

from ragcritic.evaluate import attach_adapters
from ragcritic.train import attach_critic, logprobs, update


def test_critic_updates_and_reload(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )

    def base():
        return LlamaForCausalLM(config).requires_grad_(False).eval()

    decisions = [
        (i, {"prompt": torch.tensor([1, 5, 6]), "response": torch.tensor([8 + i, 12, 2])})
        for i in range(4)
    ]
    adapters = {}
    for step, init in [(1, None), (2, tmp_path / "step-0001")]:
        model = attach_critic(base(), init)
        before = {k: p.detach().clone() for k, p in model.named_parameters()}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
        if init:
            assert any(".reference." in key for key in before)
            decisions.append((1, decisions[0][1]))
        with torch.no_grad():
            sample = decisions[0][1]
            ids = torch.cat([sample["prompt"], sample["response"]])[None, :]
            expected = (model(input_ids=ids).logits[0, 2:-1].float() / 0.8).log_softmax(-1)
            assert torch.allclose(
                logprobs(model, sample),
                expected.gather(-1, sample["response"][:, None]).squeeze(-1),
                atol=1e-6,
            )
        assert update(model, optimizer, decisions, [1.0] * 4, init is None) == 0
        assert update(model, optimizer, decisions, [1.0, -1.0, 0.0, 2.0], init is None) == (
            1 if init else 2
        )
        changed = [n for n, p in model.named_parameters() if not torch.equal(before[n], p)]
        assert changed and all("lora_" in n and ".default." in n for n in changed)
        name = f"step-{step:04d}"
        adapters[name] = str(tmp_path / name)
        model.save_pretrained(
            tmp_path / name, selected_adapters=["default"], save_embedding_layers=False
        )
    critic = SimpleNamespace(model=base())
    attach_adapters(critic, adapters)
    assert set(critic.model.peft_config) == set(adapters)
    assert not any(p.requires_grad for p in critic.model.parameters())
