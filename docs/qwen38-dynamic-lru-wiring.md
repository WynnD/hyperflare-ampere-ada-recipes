# Dynamic-LRU EXL3 MoE Architecture for Qwen3.8-Flash-Next

This document describes the GPU-native Dynamic-LRU EXL3 MoE runtime,
double-buffered VRAM staging, hoisted Hadamard prefill, and asynchronous decode
overlap implemented for `Qwen3.8-Flash-Next` on Ampere and Ada GPUs
(`SM80`/`SM86`/`SM89`).

## Configuration

`Qwen38Parameters` exposes two CLI / config parameters for Dynamic-LRU expert
caching:

- `--exl3-dynamic-lru-capacity <int>` (`0` disables Dynamic-LRU; `1 <= cap < num_experts`
  enables GPU-native Dynamic-LRU caching).
- `--exl3-expert-stats <path>` (optional `.safetensors` expert-hit statistics used
  to seed initial hot/cold placement during weight loading).

### Capacity Invariant

For both uniform-rate and mixed-rate MoE layers, `max_lru_tokens` is derived from
`max_concurrency` and `speculation` as the largest prepared decode or speculative
graph token count `<= 16` (`batch_capacities` and `parallel_speculative_shapes`).
Every Dynamic-LRU bucket enforces
`capacity >= min(num_experts_in_bucket, max_lru_tokens * num_experts_per_tok)`.
Because small-M decode and speculative graphs using the Dynamic-LRU path run
with `T <= max_lru_tokens <= 16`, a single batch activates at most
`T * top_k <= capacity` unique experts, guaranteeing zero in-batch eviction
collisions.

## Weight Layout and Mixed-Rate Bucketing

In `recipes/qwen38/weights.py`:

- Uniform-rate layers create a single `EXL3DynamicLRUSwiGLURoutedExpertsWeight`
  with a GPU `vram_pool` of `capacity` slots, full `host_weights` in mapped
  pinned host memory (`host_allocator`), and GPU-resident LRU directory tensors
  (`eid_to_slot`, `slot_to_eid`, `slot_last_used`, `lru_clock`, `stats`).
- Mixed-rate layers convert eligible lowest-bitrate expert rate groups into
  Dynamic-LRU buckets (each respecting `min(len(members), max_lru_tokens * top_k)`),
  keeping smaller higher-bitrate groups resident in VRAM. If the requested
  offload budget still has remaining slots after Dynamic-LRU bucket conversion,
  the loader spills remaining lowest-bitrate static buckets (and, when tight
  VRAM budgets require it, converts lowest-bitrate Dynamic-LRU buckets) into
  static mapped-host splits until the exact resident budget is met (failing
  closed if it cannot be satisfied). Hadamard scales (`suh`, `svh`) are packed
  contiguously in VRAM across both static and Dynamic-LRU buckets so hoisted
  single-pass Hadamard transforms require no extra host copies.
- During native export (`bootstrap.py`), `lru_w.reset_empty()` resets Dynamic-LRU
  `vram_pool` tensors and directory state so exported cores omit disposable pool
  payloads; exported graphs cold-fill dynamically on the first prefill or decode
  step.

## Execution Paths

### 1. Small-M Decode (`T <= 16`) with Async PCIe Overlap

- `DynamicLRURouteEvictKernel` (`components/exl3_dynamic_lru_kernel.py`) runs as
  a single 128-thread SMEM-indexed CuTe CTA on SM80/SM86/SM89 (with a Triton
  fallback for oversized directories). It executes hit-touch-first timestamp
  updates before allocating evictions so no active expert in the current batch
  is evicted.
- In `PreparedQwenMoE.__call__` (`recipes/qwen38/moe.py`), Dynamic-LRU buckets
  launch route lookup and `_pcie_fill_missed_experts_kernel` asynchronously on
  the per-session `decode_copy_stream` while `main_stream` executes the dense
  `shared` expert and VRAM-resident static buckets in parallel.
- `finish_async_decode_overlap` joins `decode_copy_stream` via CUDA events
  before running the fused two-kernel `EXL3MoESmallMSwiGLUW13BridgeKernel` and
  `EXL3MoESmallMW2ReduceKernel` (`components/exl3_small_m_moe.py`) on the
  updated `vram_pool`.

### 2. Large-M Prefill (`T > 16`) with 2-Ahead Double-Buffered VRAM Staging

- By default (`prefill_mode="auto"` -> `"staged"`), `PreparedEXL3DynamicLRUSwiGLURoutedExperts`
  uses a session-shared two-slot `_DynamicLRUPrefillStagePool` (`slabs[0..1]`)
  to stage cold host experts into VRAM asynchronously on `copy_stream` via
  `_plan_prefill_stage_kernel` and `_copy_prefill_stage_kernel`.
- `PreparedDecoder` (`recipes/qwen38/decoder.py`) assigns alternating slots
  `idx & 1`, primes slots `0` and `1` at the start of `forward_body`, and links
  each staged op to `ops[idx + 2]` (`next_wait_free=True`) so slot `s` is
  prefetched two ops ahead as soon as `events_free[s]` is recorded after
  `launch_down`.
- Mixed-rate layers with up to two Dynamic-LRU buckets enable hoisted
  single-pass Hadamard transforms (`_hoist_hadamard=True`) with disjoint
  per-bucket route buffers and `zero_invalid=False`.
- Both VRAM-resident and staged cold-expert GEMMs execute via the `BM=32, BN=128, BK=64`
  2D hardware-scheduled `EXL3Mul1GroupedGemmKernel` (`components/exl3_1bit_grouped_gemm.py`)
  across all nine EXL3 MUL1 bitrates (`1..6` bpw) on SM86/SM89 (and `1` bpw on
  SM80, falling back to `b12x` W4A16 for `1.5..6` bpw on SM80).
