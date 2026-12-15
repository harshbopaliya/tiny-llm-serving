"""A from-scratch GPT-2 forward pass that can use the KVCache.

Loads the real weights of `distilgpt2` / `gpt2` from the Hugging Face hub (safetensors), so
the output matches the reference implementation (checked in tests), while every tensor
operation, including cached attention, is written out here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F
from torch import nn

from .kvcache import KVCache


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 6
    n_head: int = 12
    layer_norm_epsilon: float = 1e-5
    eos_token_id: int = 50256

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head, self.head_dim = cfg.n_head, cfg.head_dim
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)

    def forward(self, x: torch.Tensor, layer: int, cache: KVCache | None) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.c_attn(x).split(c, dim=2)
        # [b, t, c] -> [b, n_head, t, head_dim]
        q, k, v = (z.view(b, t, self.n_head, self.head_dim).transpose(1, 2) for z in (q, k, v))

        past = 0
        if cache is not None:
            past = cache.length
            k, v = cache.update(layer, k, v)

        s = k.shape[2]  # total key length = past + t
        if t == 1:
            mask = None  # a single new query may attend to every cached key
        else:
            # query i sits at absolute position past+i and may see keys j <= past+i
            q_pos = torch.arange(past, past + t, device=x.device).unsqueeze(1)
            mask = torch.arange(s, device=x.device).unsqueeze(0) <= q_pos
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, layer: int, cache: KVCache | None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), layer, cache)
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.n_positions, cfg.n_embd)
        self.h = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd, eps=cfg.layer_norm_epsilon)

    def new_cache(self, max_seq: int) -> KVCache:
        p = next(self.parameters())
        return KVCache(
            self.cfg.n_layer, self.cfg.n_head, self.cfg.head_dim, min(max_seq, self.cfg.n_positions),
            dtype=p.dtype, device=p.device,
        )

    @torch.inference_mode()
    def forward(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """idx: [batch, t] token ids -> logits [batch, t, vocab]."""
        _, t = idx.shape
        start = cache.length if cache is not None else 0
        if start + t > self.cfg.n_positions:
            raise ValueError(f"sequence length {start + t} exceeds n_positions={self.cfg.n_positions}")
        pos = torch.arange(start, start + t, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for i, block in enumerate(self.h):
            x = block(x, i, cache)
        if cache is not None:
            cache.advance(t)
        return self.ln_f(x) @ self.wte.weight.T  # weight-tied LM head

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---- loading ------------------------------------------------------------------------
_CONV1D = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def load_pretrained(name: str = "distilgpt2") -> GPT:
    """Load GPT-2-family weights from the HF hub into the from-scratch module."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    with open(hf_hub_download(name, "config.json"), encoding="utf-8") as f:
        raw_cfg = json.load(f)
    known = {f.name for f in fields(GPTConfig)}
    cfg = GPTConfig(**{k: v for k, v in raw_cfg.items() if k in known})
    model = GPT(cfg)

    state = load_file(hf_hub_download(name, "model.safetensors"))
    converted = {}
    for key, tensor in state.items():
        key = key.removeprefix("transformer.")
        if key.endswith((".attn.bias", ".attn.masked_bias")) or key == "lm_head.weight":
            continue  # causal-mask buffers / tied head are not parameters here
        if key.endswith(_CONV1D):
            tensor = tensor.T  # HF GPT-2 uses Conv1D (in, out); nn.Linear wants (out, in)
        converted[key] = tensor
    missing, unexpected = model.load_state_dict(converted, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
    return model.eval()


def tiny_random_model(vocab_size: int = 260, seed: int = 0) -> GPT:
    """Small random model for tests and CI (no downloads)."""
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=vocab_size, n_positions=256, n_embd=64, n_layer=2, n_head=4, eos_token_id=256)
    model = GPT(cfg)
    for p in model.parameters():  # GPT-2 style init so logits are well scaled
        if p.dim() > 1:
            nn.init.normal_(p, std=0.02)
    return model.eval()
