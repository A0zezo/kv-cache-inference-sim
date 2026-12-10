# kv-cache-inference-sim

Two things in one small package: closed-form KV cache memory arithmetic, and a measured decode
step with and without the cache. The memory side answers "how much context fits", the compute side
answers "what does the cache actually save per token".

## Layout

```
kvcache/sim.py     ModelConfig, bytes per token, context/batch limits, cached and full attention
tests/test_sim.py  7 tests, including exact byte counts and a cached-vs-recompute equivalence check
demo.py            the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
== KV cache size
model                       KiB/token   GB @4k  GB @32k   max ctx 8GiB  batch @8k
small (12L, 12H, 64d)              36     0.14     1.12         233016         28
7B-ish (32L, 32H, 128d)           512     2.00    16.00          16384          2
13B-ish (40L, 40H, 128d)          800     3.12    25.00          10485          1
7B-ish in fp32                   1024     4.00    32.00           8192          1

== decode cost: one new token, cached keys/values vs recomputing the prefix
   (4 layers, 8 heads, head_dim 64, batch 1, best of 3 runs)
 seq len  cached ms  recompute ms  speedup
     128       0.45          4.98     11.0x
     512       0.89        124.16    138.9x
    1024       1.78        464.19    260.7x
    2048       4.55       1645.39    362.0x
    4096       8.56       6958.26    812.7x
```

`python -m pytest -q`:

```
7 passed in 0.34s
```

## What the numbers say

- Cache size is 2 (K and V) x layers x heads x head_dim x bytes per token. For a 7B-shaped model
  (32 layers, 32 heads, head_dim 128, fp16) that is 512 KiB per token, 2 GiB at 4k context and
  16 GiB at 32k. A 13B-shaped model reaches 25 GiB at 32k.
- At 8k context a 7B-shaped cache fits a batch of 2 in an 8 GiB budget; the same model in fp32 fits
  a batch of 1 and needs 4 GiB per sequence at 4k.
- The cache pays for itself in compute immediately. Decoding one token against a 128-token prefix
  is 11x cheaper than recomputing the prefix; at 4096 tokens it is 813x cheaper. The cached cost
  grows linearly with context, the recompute cost quadratically.

## Limits

- Memory numbers cover the KV cache only. Weights, activations, allocator fragmentation and the
  runtime's own overhead are excluded, and in practice weights dominate.
- The timing section uses a reduced model (4 layers, 8 heads, head_dim 64) so it runs in seconds.
  The ratio, not the absolute milliseconds, is the transferable part.
- Attention is the only operation modelled. Real decode steps also run the FFN and the output
  projection, which do not shrink with the cache, so end-to-end speedups are smaller.
- Single-precision numpy on one machine; no batching, no paged attention, no quantised cache.
