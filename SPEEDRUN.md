# DFlash Engine Speedrun Engine

`dflash_engine/speedrun/` is a from-scratch inference engine for DFlash block-diffusion speculative
decoding (Qwen3 target + 5-layer DFlash drafter), modeled on `rapidtinyrec/speedrun/`.

## Module Map

| File | Purpose |
| :--- | :--- |
| `speedrun/model.py` | `PackedQwen3Target` (packed `qkv_proj` + `gate_up_proj`, shared per-step causal mask, selective 5-layer feature capture without `output_hidden_states=True`) and `PackedDFlashDraft` (packed `kv_proj` single GEMM over `[ctx; noise]`, packed `gate_up_proj`, fused QK-norm/RoPE/KV-write). |
| `speedrun/kernels.py` | Custom Triton GPU kernels (`_triton_kv_norm_rope_write_kernel`, `_triton_dflash_block_attn_kernel`), folded-query-head Metal/Flash SDPA non-Triton fast path, pure-PyTorch reference implementations, and `self_check_kernels()`. |
| `speedrun/engine.py` | `SpeedrunDFlashEngine`: persistent pre-allocated `StaticKVArena`s across requests (zero per-request allocation, O(1) rollback, non-polluting ephemeral noise KV), bucketed CUDA-graph runner (`B ∈ {2,4,8,12,16}`), zero-overhead NVTX ranges, and pluggable `AdaptiveBlockController`. |
| `speedrun/mlx_engine.py` | Apple Silicon Metal (`mlx`) optimization fusing upstream 4-GEMM `DFlashAttention` (`k_proj(ctx)`, `v_proj(ctx)`, `k_proj(x)`, `v_proj(x)`) into a single packed `kv_proj` GEMM + contiguous RoPE pass. |

## Core Kernel & Memory Tricks

1. **Folded-Query-Head Non-Causal Block Attention (`dflash_block_attention`)**:
   For Qwen3-8B (`32` query heads, `8` KV heads, `G = 4` query heads per KV head, block size `B ≤ 16`),
   folding `(G, B)` into a single `G·B ≤ 64` query-row block per KV head lets both our Triton online-softmax
   kernel (CUDA) and `F.scaled_dot_product_attention` (Metal MPS / FlashAttention) read K and V **once per KV head**
   with zero `repeat_interleave` memory copy.
   On Apple M1 Pro MPS, folded-head SDPA measured **0.0394 ms vs 0.0523 ms (`enable_gqa`, 1.33× faster)**
   and **vs 0.0934 ms (unfused eager matmul+softmax, 2.37× faster)**.
2. **Non-Polluting Adjacent Ephemeral Noise KV (`StaticKVArena.update_ctx_and_attend_kv`)**:
   Context KV (`ctx_len`) is written to `[seq_len : seq_len + ctx_len]` and ephemeral noise KV (`q_len`)
   is written immediately adjacent to `[seq_len + ctx_len : seq_len + ctx_len + q_len]`, while `_layer_lens`
   advances only by `ctx_len`. The attention kernel sees one contiguous slice `[0 : seq_len + ctx_len + q_len]`
   with zero `torch.cat` and zero post-step draft KV crop.
3. **Bucketed CUDA Graphs + Adaptive Block Sizing (`CompiledGraphRunner`)**:
   Adaptive controllers (`EntropyRooflineController`, `EwmaAcceptanceController`) snap block sizes to discrete
   captured buckets `{1, 2, 4, 8, 12, 16}` with hysteresis, preserving O(1) CUDA-graph replay even when
   concurrency or context length changes dynamically.

## Running Kernel Self-Checks & Local Speedrun

```bash
.venv/bin/python -m dflash_engine kernel-check --device mps   # or --device cuda on NVIDIA GPUs
.venv/bin/pytest tests/test_exactness_ablations.py tests/test_triton_reference_parity.py -v
```
