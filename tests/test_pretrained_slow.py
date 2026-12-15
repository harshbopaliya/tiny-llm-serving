"""Checks against the real distilgpt2 weights. Run with: pytest -m slow"""

import pytest
import torch

pytestmark = pytest.mark.slow


def test_from_scratch_gpt2_matches_huggingface():
    from transformers import AutoModelForCausalLM

    from tinyserve.model import load_pretrained
    from tinyserve.tokenizer import HFTokenizer

    ours = load_pretrained("distilgpt2")
    ref = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
    ids = torch.tensor([HFTokenizer("distilgpt2").encode("The quick brown fox jumps over the lazy dog")])
    with torch.inference_mode():
        expected = ref(ids).logits
    assert torch.allclose(ours(ids), expected, atol=1e-3)

    cache = ours.new_cache(64)
    step = torch.cat([ours(ids[:, :5], cache)] + [ours(ids[:, i : i + 1], cache) for i in range(5, ids.shape[1])], 1)
    assert torch.allclose(step, expected, atol=1e-3)
