"""Ablation 02: Pre-allocated static KV-cache arena with O(1) rollback and non-polluting draft KV.

Eliminates two major memory-bandwidth & allocator bottlenecks in z-lab/dflash:
1. DynamicCache performs `torch.cat` + reallocation across all 36 target layers and
   all 5 draft layers on every step, followed by `.crop()` slicing & copying.
   `StaticKVArena` pre-allocates contiguous `[L, B, H_kv, max_len, D]` buffers once
   and updates/rolls back via a single O(1) integer cursor `seq_len`.
2. Upstream DFlash writes BOTH persistent context KV and ephemeral noise KV into
   `past_key_values_draft`, only to crop the noise KV back off 2 lines later.
   `update_ctx_and_attend_kv` commits ONLY `k_ctx, v_ctx` into persistent slots
   `[seq_len : seq_len + ctx_len]` and stages `k_noise, v_noise` directly adjacent
   at `[seq_len + ctx_len : seq_len + ctx_len + q_len]` without advancing `seq_len`
   past `ctx_len` — giving a single contiguous slice `[0 : seq_len + ctx_len + q_len]`
   for SDPA with ZERO `torch.cat` and ZERO post-step draft crop!
"""

from __future__ import annotations

import torch


class StaticKVArena:
    """Contiguous pre-allocated KV arena compatible with CUDA graphs."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim

        # Allocate single contiguous K and V tensors for clean memory locality & CUDA graph addresses.
        self.k_cache = torch.zeros(
            (num_layers, batch_size, num_kv_heads, max_seq_len, head_dim),
            device=device,
            dtype=dtype,
        )
        self.v_cache = torch.zeros(
            (num_layers, batch_size, num_kv_heads, max_seq_len, head_dim),
            device=device,
            dtype=dtype,
        )
        self._layer_lens = [0] * num_layers
        self.alloc_count = 0
        self.crop_count = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._layer_lens[layer_idx]

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard in-place KV append for the target model."""
        start = self._layer_lens[layer_idx]
        n = int(k.shape[-2])
        end = start + n
        if end > self.max_seq_len:
            raise RuntimeError(f"StaticKVArena overflow: {end} > {self.max_seq_len}")
        self.k_cache[layer_idx, :, :, start:end, :].copy_(k)
        self.v_cache[layer_idx, :, :, start:end, :].copy_(v)
        self._layer_lens[layer_idx] = end
        return self.k_cache[layer_idx, :, :, :end, :], self.v_cache[layer_idx, :, :, :end, :]

    def update_ctx_and_attend_kv(
        self,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        k_noise: torch.Tensor,
        v_noise: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Persist context KV and stage ephemeral noise KV contiguously without cropping."""
        start = self._layer_lens[layer_idx]
        ctx_len = int(k_ctx.shape[-2])
        q_len = int(k_noise.shape[-2])
        ctx_end = start + ctx_len
        total_end = ctx_end + q_len
        if total_end > self.max_seq_len:
            raise RuntimeError(f"StaticKVArena draft overflow: {total_end} > {self.max_seq_len}")

        if ctx_len > 0:
            self.k_cache[layer_idx, :, :, start:ctx_end, :].copy_(k_ctx)
            self.v_cache[layer_idx, :, :, start:ctx_end, :].copy_(v_ctx)
        if q_len > 0:
            self.k_cache[layer_idx, :, :, ctx_end:total_end, :].copy_(k_noise)
            self.v_cache[layer_idx, :, :, ctx_end:total_end, :].copy_(v_noise)

        # Advance persistent length ONLY by ctx_len; noise slots are overwritten on next step.
        self._layer_lens[layer_idx] = ctx_end
        return (
            self.k_cache[layer_idx, :, :, :total_end, :],
            self.v_cache[layer_idx, :, :, :total_end, :],
        )

    def crop(self, max_length: int) -> None:
        """O(1) pointer rollback — zero memory copies."""
        for i in range(self.num_layers):
            if self._layer_lens[i] > max_length:
                self._layer_lens[i] = max_length

    def reset(self) -> None:
        for i in range(self.num_layers):
            self._layer_lens[i] = 0
