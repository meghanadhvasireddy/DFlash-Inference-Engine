"""From-scratch high-performance DFlash speedrun engine (CUDA/Triton + Apple Silicon MLX)."""

from .engine import SpeedrunConfig, SpeedrunDFlashEngine
from .kernels import (
    HAS_TRITON,
    dflash_block_attention,
    fused_qk_norm_rope_kv_write,
    greedy_verify_kernel,
    self_check_kernels,
)
from .model import PackedDFlashDraft, PackedQwen3Target

__all__ = [
    "HAS_TRITON",
    "PackedDFlashDraft",
    "PackedQwen3Target",
    "SpeedrunConfig",
    "SpeedrunDFlashEngine",
    "dflash_block_attention",
    "fused_qk_norm_rope_kv_write",
    "greedy_verify_kernel",
    "self_check_kernels",
]
