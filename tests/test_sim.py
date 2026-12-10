import time

import numpy as np
import pytest

from kvcache import (ModelConfig, decode_step_cached, full_forward, kv_cache_bytes,
                     max_batch_size, max_context_len)

SEVEN_B = ModelConfig("7B-ish", layers=32, heads=32, head_dim=128, dtype_bytes=2)


def test_bytes_per_token_for_a_7b_shaped_model():
    # 2 (K and V) * 32 layers * 32 heads * 128 dims * 2 bytes = 524288 bytes = 512 KiB
    assert SEVEN_B.kv_bytes_per_token == 524_288
    assert SEVEN_B.kv_bytes_per_token_kib == 512.0


def test_cache_size_scales_with_context_and_batch():
    assert kv_cache_bytes(SEVEN_B, 4096) == 2_147_483_648          # 2 GiB
    assert kv_cache_bytes(SEVEN_B, 4096, batch=4) == 8 * 2 ** 30
    assert kv_cache_bytes(SEVEN_B, 0) == 0


def test_context_and_batch_limits_from_a_budget():
    eight_gib = 8 * 2 ** 30
    assert max_context_len(SEVEN_B, eight_gib) == 16384
    assert max_batch_size(SEVEN_B, 8192, eight_gib) == 2
    assert max_batch_size(SEVEN_B, 32768, eight_gib) == 0


def test_dtype_changes_the_footprint_linearly():
    fp32 = ModelConfig("7B fp32", layers=32, heads=32, head_dim=128, dtype_bytes=4)
    assert fp32.kv_bytes_per_token == 2 * SEVEN_B.kv_bytes_per_token


def test_cached_decode_matches_the_last_row_of_a_full_forward():
    rng = np.random.default_rng(0)
    seq, d = 16, 8
    Q, K, V = rng.normal(size=(seq, d)), rng.normal(size=(seq, d)), rng.normal(size=(seq, d))
    full = full_forward(Q, K, V)
    cached = decode_step_cached(Q[-1:], K, V)
    assert np.allclose(full[-1], cached[0], atol=1e-12)


def test_cached_decode_is_faster_at_long_context():
    rng = np.random.default_rng(1)
    seq, d = 2048, 64
    Q, K, V = rng.normal(size=(seq, d)), rng.normal(size=(seq, d)), rng.normal(size=(seq, d))

    def best_of(fn, repeats=5):
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return min(times)

    with_cache = best_of(lambda: decode_step_cached(Q[-1:], K, V))
    without = best_of(lambda: full_forward(Q, K, V))
    assert with_cache < without


def test_validation():
    with pytest.raises(ValueError):
        ModelConfig("bad", layers=0, heads=1, head_dim=1)
    with pytest.raises(ValueError):
        kv_cache_bytes(SEVEN_B, -1)
    with pytest.raises(ValueError):
        max_context_len(SEVEN_B, 1024, batch=0)
    with pytest.raises(ValueError):
        decode_step_cached(np.zeros((2, 4)), np.zeros((3, 4)), np.zeros((3, 4)))
