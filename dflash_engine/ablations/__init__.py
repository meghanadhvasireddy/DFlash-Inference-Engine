"""Paired-ablation ladder for DFlash speculative decoding.

Each rung isolates one systems bottleneck found in upstream z-lab/dflash:
  Rung 0 (baseline):       Faithful eager DFlash reference (all-layer hidden capture,
                           dynamic KV concat/crop, 4 separate K/V GEMMs, host syncs).
  Rung 1 (layer_hooks):    Selective forward hooks on only the 5 target_layer_ids.
  Rung 2 (static_kv):      Pre-allocated static KV arenas with O(1) pointer rollback
                           and non-polluting ephemeral noise KV for the drafter.
  Rung 3 (fused_kv_proj):  Packed W_kv projection + single [ctx; noise] GEMM per layer.
  Rung 4 (zero_sync):      GPU-resident verification, acceptance count, and cursor update
                           eliminating per-step CPU-GPU stalls.
  Rung 5 (compiled_graph): torch.compile + bucketed CUDA-graph replay over static arenas.
"""

from .baseline import (
    MiniQwen3DFlashDraft,
    MiniQwen3Target,
    ReferenceDynamicCache,
    StepStats,
    baseline_dflash_generate,
    make_toy_qwen3_dflash_pair,
)
from .compiled_graph import CompiledGraphRunner
from .fused_kv_proj import FusedDraftAttentionAdapter, fuse_draft_model_kv_projections
from .layer_hooks import SelectiveLayerCapture
from .stack import ABLATION_RUNGS, AblationConfig, run_ablation_generate
from .static_kv_arena import StaticKVArena
from .zero_sync_verify import ZeroSyncVerifyBuffer, greedy_verify_gpu, rejection_verify_gpu

__all__ = [
    "ABLATION_RUNGS",
    "AblationConfig",
    "CompiledGraphRunner",
    "FusedDraftAttentionAdapter",
    "MiniQwen3DFlashDraft",
    "MiniQwen3Target",
    "ReferenceDynamicCache",
    "SelectiveLayerCapture",
    "StaticKVArena",
    "StepStats",
    "ZeroSyncVerifyBuffer",
    "baseline_dflash_generate",
    "fuse_draft_model_kv_projections",
    "greedy_verify_gpu",
    "make_toy_qwen3_dflash_pair",
    "rejection_verify_gpu",
    "run_ablation_generate",
]
