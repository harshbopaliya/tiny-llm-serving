"""A preallocated key/value cache for autoregressive decoding.

Without a cache, generating token n re-runs attention over all n previous tokens, so a
completion of N tokens costs O(N^2) work. With a cache, each step computes K/V only for the
newest token and appends it, so each step is O(n) attention and O(1) projection work.

Layout: one contiguous tensor per K and V, shaped
    [n_layer, batch, n_head, max_seq, head_dim]
allocated once up front, so decoding never reallocates or copies a growing tensor.
"""

from __future__ import annotations

import torch


class CacheOverflowError(RuntimeError):
    pass


class KVCache:
    def __init__(
        self,
        n_layer: int,
        n_head: int,
        head_dim: int,
        max_seq: int,
        batch: int = 1,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ):
        shape = (n_layer, batch, n_head, max_seq, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.max_seq = max_seq
        self.length = 0  # number of positions already written (same for every layer)

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write K/V for the new positions of `layer`; return K/V for all positions so far.

        k, v: [batch, n_head, T, head_dim] for the T new tokens.
        """
        t = k.shape[2]
        end = self.length + t
        if end > self.max_seq:
            raise CacheOverflowError(f"KV cache full: {end} > max_seq={self.max_seq}")
        self.k[layer, :, :, self.length : end] = k
        self.v[layer, :, :, self.length : end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def advance(self, t: int) -> None:
        """Commit T new positions; called once per forward pass after every layer has written."""
        self.length += t

    def reset(self) -> None:
        self.length = 0

    @property
    def nbytes(self) -> int:
        return self.k.element_size() * self.k.nelement() * 2

    @staticmethod
    def bytes_per_token(n_layer: int, n_head: int, head_dim: int, dtype_bytes: int = 4) -> int:
        return 2 * n_layer * n_head * head_dim * dtype_bytes
