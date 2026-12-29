"""Production HuggingFace Qwen3 + z-lab/DFlash speedrun adapter for NVIDIA GPUs.

Wires all DFlash Engine systems optimizations directly onto real HuggingFace checkpoints
(`Qwen/Qwen3-8B`, `Qwen/Qwen3-4B`, `z-lab/Qwen3-8B-DFlash-b16`, `z-lab/Qwen3-4B-DFlash-b16`):
  1. `HFStaticKVCache`: HuggingFace `Cache`-compatible contiguous static KV arena with
     O(1) pointer rollback (`crop`) and zero `torch.cat` allocations across all 36 target
     + 5 draft layers. Safe for `torch.compile` and CUDA graphs.
  2. `patch_hf_dflash_draft_fused`: In-place fuses the 4 separate draft K/V projections
     (`k_proj(ctx)`, `k_proj(noise)`, `v_proj(ctx)`, `v_proj(noise)`) into 1 packed
     `kv_proj` GEMM over `[ctx; noise]`, dispatches K-norm + RoPE + non-polluting static-KV
     write to `_triton_kv_norm_rope_write_kernel`, and runs folded-query-head non-causal
     block attention via `_triton_dflash_block_attn_kernel` / folded SDPA.
  3. `patch_hf_mlp_gate_up`: In-place packs `[gate_proj; up_proj]` -> `gate_up_proj` on
     both Qwen3 target and DFlash draft MLP blocks.
"""

from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.cache_utils import Cache as _HFCacheBase
except Exception:  # pragma: no cover
    _HFCacheBase = object  # type: ignore[misc,assignment]

from .speedrun.kernels import (
    dflash_block_attention,
    fused_qk_norm_rope_kv_write,
    fused_rms_norm,
    fused_swiglu_gate_up,
)


class HFStaticKVCache(_HFCacheBase):
    """Contiguous static KV-cache arena implementing HuggingFace `Cache` protocol.

    Eliminates per-step `DynamicCache` concatenations and crop copies across all layers.
    Works with both standard causal target attention (`update`) and DFlash non-polluting
    ephemeral noise KV (`update_ctx_and_noise`).
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_cache_len: int,
        head_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ):
        # Compatible with both transformers 4.x and 5.x Cache base class
        self.layers: list[Any] = []
        self.num_layers = num_layers
        self._batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_cache_len = max_cache_len
        self.head_dim = head_dim

        self.k_cache = torch.zeros(
            (num_layers, batch_size, num_kv_heads, max_cache_len, head_dim),
            device=device,
            dtype=dtype,
        )
        self.v_cache = torch.zeros(
            (num_layers, batch_size, num_kv_heads, max_cache_len, head_dim),
            device=device,
            dtype=dtype,
        )
        self._seen = [0] * num_layers
        self._seen_tokens = 0

    @property
    def is_compileable(self) -> bool:
        return True

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def __len__(self) -> int:
        return self.num_layers

    def __getitem__(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = self._seen[layer_idx]
        return self.k_cache[layer_idx, :, :, :end, :], self.v_cache[layer_idx, :, :, :end, :]

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        idx = 0 if layer_idx is None else layer_idx
        return self._seen[idx] if idx < self.num_layers else 0

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def get_max_length(self) -> int:
        return self.max_cache_len

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, cache_position: torch.Tensor | int, layer_idx: int) -> tuple[int, int]:
        """Transformers 5.x Cache protocol: returns (kv_length, kv_offset)."""
        query_length = int(cache_position) if isinstance(cache_position, int) else int(cache_position.shape[0])
        past_seen = self.get_seq_length(layer_idx)
        return past_seen + query_length, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = self._seen[layer_idx]
        n = int(key_states.shape[-2])
        end = start + n
        if end > self.max_cache_len:
            raise RuntimeError(f"HFStaticKVCache overflow at layer {layer_idx}: {end} > {self.max_cache_len}")
        self.k_cache[layer_idx, :, :, start:end, :].copy_(key_states)
        self.v_cache[layer_idx, :, :, start:end, :].copy_(value_states)
        self._seen[layer_idx] = end
        if layer_idx == 0:
            self._seen_tokens = end
        return self.k_cache[layer_idx, :, :, :end, :], self.v_cache[layer_idx, :, :, :end, :]

    def crop(self, max_length: int) -> None:
        """O(1) rollback: matches Transformers 5.x negative `tokens_to_remove` or positive `max_length`."""
        if max_length < 0:
            target_len = max(0, self.get_seq_length(0) + max_length)
        else:
            target_len = max_length
        for i in range(self.num_layers):
            if self._seen[i] > target_len:
                self._seen[i] = target_len
        self._seen_tokens = self._seen[0] if self._seen else 0

    def reset(self) -> None:
        for i in range(self.num_layers):
            self._seen[i] = 0
        self._seen_tokens = 0


def patch_hf_mlp_gate_up(model: nn.Module) -> int:
    """In-place fuse `gate_proj` + `up_proj` -> single `gate_up_proj` GEMM on Qwen3 / DFlash MLPs."""
    patched = 0
    for mod in model.modules():
        if (
            hasattr(mod, "gate_proj")
            and hasattr(mod, "up_proj")
            and hasattr(mod, "down_proj")
            and isinstance(mod.gate_proj, nn.Linear)
            and isinstance(mod.up_proj, nn.Linear)
            and not hasattr(mod, "_dflash_engine_mlp_fused")
        ):
            if mod.gate_proj.bias is not None or mod.up_proj.bias is not None:
                continue
            inter = mod.gate_proj.out_features
            dev = mod.gate_proj.weight.device
            dt = mod.gate_proj.weight.dtype
            gu = nn.Linear(mod.gate_proj.in_features, 2 * inter, bias=False, device=dev, dtype=dt)
            with torch.no_grad():
                gu.weight[:inter].copy_(mod.gate_proj.weight)
                gu.weight[inter:].copy_(mod.up_proj.weight)
            mod.gate_up_proj = gu
            mod._inter_dim = inter
            mod._dflash_engine_mlp_fused = True
            # Free redundant separate weights to reclaim VRAM on 24-48 GB GPUs
            del mod.gate_proj
            del mod.up_proj

            def _fused_mlp_fwd(self_mlp, x: torch.Tensor) -> torch.Tensor:
                return self_mlp.down_proj(fused_swiglu_gate_up(self_mlp.gate_up_proj(x)))

            mod.forward = types.MethodType(_fused_mlp_fwd, mod)
            patched += 1
    return patched


def patch_hf_rmsnorm_triton(model: nn.Module) -> int:
    """In-place replace HuggingFace RMSNorm modules with our single-pass Triton RMSNorm kernel."""
    patched = 0
    for mod in model.modules():
        cls_name = type(mod).__name__.lower()
        if (
            "rmsnorm" in cls_name
            and hasattr(mod, "weight")
            and isinstance(mod.weight, nn.Parameter)
            and not hasattr(mod, "_dflash_engine_rmsnorm_fused")
        ):
            eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
            mod._rdf_eps = eps
            mod._dflash_engine_rmsnorm_fused = True

            def _triton_rmsnorm_fwd(self_norm, hidden_states: torch.Tensor) -> torch.Tensor:
                return fused_rms_norm(hidden_states, self_norm.weight, self_norm._rdf_eps)

            mod.forward = types.MethodType(_triton_rmsnorm_fwd, mod)
            patched += 1
    return patched


def patch_hf_dflash_draft_fused(draft_model: nn.Module) -> int:
    """In-place fuse `Qwen3DFlashAttention` layers in a loaded HF `z-lab/*-DFlash` draft model.

    Replaces the 4 separate K/V linear calls + `torch.cat` + `DynamicCache.update` + crop
    with 1 packed `kv_proj` GEMM + Triton fused K-norm/RoPE/KV-write + folded-head block attention.
    """
    patched = 0
    layers = getattr(draft_model, "layers", None)
    if layers is None:
        return 0

    for layer_idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None or hasattr(attn, "_dflash_engine_attn_fused"):
            continue
        if not (hasattr(attn, "k_proj") and hasattr(attn, "v_proj") and hasattr(attn, "q_proj")):
            continue
        if attn.k_proj.bias is not None or attn.v_proj.bias is not None:
            continue

        kv_dim = attn.k_proj.out_features
        dev = attn.k_proj.weight.device
        dt = attn.k_proj.weight.dtype
        kv_proj = nn.Linear(attn.k_proj.in_features, 2 * kv_dim, bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            kv_proj.weight[:kv_dim].copy_(attn.k_proj.weight)
            kv_proj.weight[kv_dim:].copy_(attn.v_proj.weight)

        attn.kv_proj = kv_proj
        attn._kv_dim = kv_dim
        attn._num_kv_heads = kv_dim // attn.head_dim
        attn._num_heads = attn.q_proj.out_features // attn.head_dim
        attn._layer_idx_rdf = layer_idx
        attn._dflash_engine_attn_fused = True
        del attn.k_proj
        del attn.v_proj

        def _fused_dflash_attn_fwd(
            self_attn,
            hidden_states: torch.Tensor,
            target_hidden: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            past_key_values: Any = None,
            **kwargs,
        ) -> tuple[torch.Tensor, None]:
            bsz, q_len, _ = hidden_states.shape
            ctx_len = target_hidden.shape[1]

            q_raw = self_attn.q_proj(hidden_states).view(bsz, q_len, self_attn._num_heads, self_attn.head_dim)
            kv_in = torch.cat((target_hidden, hidden_states), dim=1)
            kv = self_attn.kv_proj(kv_in)
            k_raw, v_raw = kv.split(self_attn._kv_dim, dim=-1)
            k_raw = k_raw.view(bsz, ctx_len + q_len, self_attn._num_kv_heads, self_attn.head_dim)
            v_raw = v_raw.view(bsz, ctx_len + q_len, self_attn._num_kv_heads, self_attn.head_dim)

            cos, sin = position_embeddings
            if isinstance(past_key_values, HFStaticKVCache):
                lidx = self_attn._layer_idx_rdf
                ctx_start = past_key_values.get_seq_length(lidx)
                q, total_kv_len = fused_qk_norm_rope_kv_write(
                    q_raw,
                    k_raw,
                    v_raw,
                    self_attn.q_norm.weight,
                    self_attn.k_norm.weight,
                    cos,
                    sin,
                    past_key_values.k_cache[lidx],
                    past_key_values.v_cache[lidx],
                    ctx_start,
                    ctx_len,
                    eps=getattr(self_attn.q_norm, "variance_epsilon", getattr(self_attn.q_norm, "eps", 1e-6)),
                )
                # Advance persistent draft KV length ONLY by ctx_len (ephemeral noise KV requires 0 crop!)
                past_key_values._seen[lidx] = ctx_start + ctx_len
                if lidx == 0:
                    past_key_values._seen_tokens = ctx_start + ctx_len

                attn_out = dflash_block_attention(
                    q,
                    past_key_values.k_cache[lidx],
                    past_key_values.v_cache[lidx],
                    total_kv_len,
                    scale=self_attn.scaling,
                )
            else:
                # Fallback if caller passed a DynamicCache
                from .ablations.baseline import apply_rotary_pos_emb

                q = self_attn.q_norm(q_raw).transpose(1, 2)
                k = self_attn.k_norm(k_raw).transpose(1, 2)
                v = v_raw.transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if past_key_values is not None:
                    k, v = past_key_values.update(k, v, self_attn._layer_idx_rdf)
                groups = self_attn._num_heads // self_attn._num_kv_heads
                q_folded = q.view(bsz, self_attn._num_kv_heads, groups * q_len, self_attn.head_dim)
                attn_out = F.scaled_dot_product_attention(q_folded, k, v, scale=self_attn.scaling, is_causal=False)
                attn_out = attn_out.view(bsz, self_attn._num_heads, q_len, self_attn.head_dim)

            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self_attn._num_heads * self_attn.head_dim)
            return self_attn.o_proj(attn_out), None

        attn.forward = types.MethodType(_fused_dflash_attn_fwd, attn)
        patched += 1

    return patched
