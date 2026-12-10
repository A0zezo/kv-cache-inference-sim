"""What the cache costs in memory, and what it saves in compute."""
import time

import numpy as np

from kvcache import (ModelConfig, decode_step_cached, full_forward, kv_cache_bytes,
                     max_batch_size, max_context_len)

GIB = 2 ** 30
configs = [
    ModelConfig("small (12L, 12H, 64d)", layers=12, heads=12, head_dim=64),
    ModelConfig("7B-ish (32L, 32H, 128d)", layers=32, heads=32, head_dim=128),
    ModelConfig("13B-ish (40L, 40H, 128d)", layers=40, heads=40, head_dim=128),
    ModelConfig("7B-ish in fp32", layers=32, heads=32, head_dim=128, dtype_bytes=4),
]
print("== KV cache size")
print(f"{'model':<26}{'KiB/token':>11}{'GB @4k':>9}{'GB @32k':>9}{'max ctx 8GiB':>15}{'batch @8k':>11}")
for cfg in configs:
    print(f"{cfg.name:<26}{cfg.kv_bytes_per_token_kib:>11.0f}"
          f"{kv_cache_bytes(cfg, 4096) / GIB:>9.2f}{kv_cache_bytes(cfg, 32768) / GIB:>9.2f}"
          f"{max_context_len(cfg, 8 * GIB):>15}{max_batch_size(cfg, 8192, 8 * GIB):>11}")

print()
print("== decode cost: one new token, cached keys/values vs recomputing the prefix")
print("   (4 layers, 8 heads, head_dim 64, batch 1, best of 3 runs)")
LAYERS, HEADS, D = 4, 8, 64
rng = np.random.default_rng(0)
print(f"{'seq len':>8}{'cached ms':>11}{'recompute ms':>14}{'speedup':>9}")
for seq in (128, 512, 1024, 2048, 4096):
    Ks = [rng.normal(size=(seq, D)) for _ in range(LAYERS * HEADS)]
    Vs = [rng.normal(size=(seq, D)) for _ in range(LAYERS * HEADS)]
    Qs = [rng.normal(size=(seq, D)) for _ in range(LAYERS * HEADS)]
    q_last = [Q[-1:] for Q in Qs]

    def cached():
        for q, K, V in zip(q_last, Ks, Vs):
            decode_step_cached(q, K, V)

    def recompute():
        for Q, K, V in zip(Qs, Ks, Vs):
            full_forward(Q, K, V)

    def best(fn):
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return min(times)

    c = best(cached)
    r = best(recompute)
    print(f"{seq:>8}{c * 1000:>11.2f}{r * 1000:>14.2f}{r / c:>9.1f}x")
