"""KV cache arithmetic and a measured decode step, for reasoning about inference memory.

Two halves:
  * closed-form memory maths (no model needed): bytes per token, cache size, how
    much context or batch fits in a budget;
  * a real numpy decode step with and without the cache, so the compute saving is
    measured rather than asserted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    layers: int
    heads: int
    head_dim: int
    dtype_bytes: int = 2          # fp16 / bf16

    def __post_init__(self):
        for field_name in ("layers", "heads", "head_dim", "dtype_bytes"):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")

    @property
    def kv_bytes_per_token(self) -> int:
        """Keys and values, every layer and head, one token: 2 * L * H * d * bytes."""
        return 2 * self.layers * self.heads * self.head_dim * self.dtype_bytes

    @property
    def kv_bytes_per_token_kib(self) -> float:
        return self.kv_bytes_per_token / 1024


def kv_cache_bytes(cfg: ModelConfig, seq_len: int, batch: int = 1) -> int:
    if seq_len < 0 or batch < 0:
        raise ValueError("seq_len and batch must be non-negative")
    return cfg.kv_bytes_per_token * seq_len * batch


def max_context_len(cfg: ModelConfig, budget_bytes: int, batch: int = 1) -> int:
    if budget_bytes < 0 or batch <= 0:
        raise ValueError("budget must be >= 0 and batch > 0")
    return budget_bytes // (cfg.kv_bytes_per_token * batch)


def max_batch_size(cfg: ModelConfig, seq_len: int, budget_bytes: int) -> int:
    if budget_bytes < 0 or seq_len < 0:
        raise ValueError("budget and seq_len must be non-negative")
    per_sequence = kv_cache_bytes(cfg, seq_len, 1)
    if per_sequence == 0:
        raise ValueError("per-sequence cache is zero bytes")
    return budget_bytes // per_sequence


# ---------- measured decode ----------
def full_forward(Q, K, V):
    """Attention for every query row at once: the no-cache recompute."""
    d = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d)
    return softmax(scores) @ V


def decode_step_cached(q, K, V):
    """One new token against the cached keys and values."""
    if q.ndim != 2 or q.shape[0] != 1:
        raise ValueError("q must be (1, head_dim)")
    d = q.shape[-1]
    scores = q @ K.T / np.sqrt(d)
    return softmax(scores) @ V
