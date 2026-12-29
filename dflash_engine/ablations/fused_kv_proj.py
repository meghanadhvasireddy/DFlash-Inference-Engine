"""Ablation 03: Packed W_kv projection + single [ctx; noise] GEMM for DFlash draft layers.

In upstream `z-lab/dflash/dflash/model.py`, each draft layer calls:
    k_ctx   = self.k_proj(target_hidden)
    k_noise = self.k_proj(hidden_states)
    v_ctx   = self.v_proj(target_hidden)
    v_noise = self.v_proj(hidden_states)
    k = torch.cat([k_ctx, k_noise], dim=1)
    v = torch.cat([v_ctx, v_noise], dim=1)

For memory-bandwidth-bound decoding (B=1, ctx_len <= 16, q_len = 16), reading
`k_proj.weight` twice and `v_proj.weight` twice wastes 2x HBM weight bandwidth and
launches 4 small GEMMs + 2 cats per draft layer (20 GEMMs across 5 layers).

Packing `[W_k; W_v]` into a single `kv_proj` linear layer and concatenating the
small input activations `[target_hidden, hidden_states]` ONCE reduces those 4 GEMMs
+ 2 output cats to **1 single GEMM** per draft layer — cutting draft K/V weight reads
by 2x and kernel launches by 4x while remaining mathematically identical.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baseline import DFlashAttention, MiniQwen3DFlashDraft, apply_rotary_pos_emb


class FusedDraftAttentionAdapter(nn.Module):
    """Drop-in replacement for `DFlashAttention` with packed `kv_proj` and zero output cat."""

    def __init__(self, src: DFlashAttention):
        super().__init__()
        self.layer_idx = src.layer_idx
        self.num_heads = src.num_heads
        self.num_kv_heads = src.num_kv_heads
        self.head_dim = src.head_dim
        self.num_kv_groups = src.num_kv_groups
        self.scaling = src.scaling
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.q_proj = src.q_proj
        self.o_proj = src.o_proj
        self.q_norm = src.q_norm
        self.k_norm = src.k_norm

        # Pack [W_k; W_v] -> [2 * kv_dim, hidden_size] on source device & dtype
        has_bias = src.k_proj.bias is not None
        self.kv_proj = nn.Linear(
            src.k_proj.in_features,
            2 * self.kv_dim,
            bias=has_bias,
            device=src.k_proj.weight.device,
            dtype=src.k_proj.weight.dtype,
        )
        with torch.no_grad():
            self.kv_proj.weight[: self.kv_dim].copy_(src.k_proj.weight)
            self.kv_proj.weight[self.kv_dim :].copy_(src.v_proj.weight)
            if has_bias:
                assert src.k_proj.bias is not None and src.v_proj.bias is not None
                self.kv_proj.bias[: self.kv_dim].copy_(src.k_proj.bias)
                self.kv_proj.bias[self.kv_dim :].copy_(src.v_proj.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Any,
        ephemeral_noise_kv: bool = False,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = target_hidden.shape[1]

        q = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)

        # Single fused GEMM for both context and noise tokens, both K and V.
        kv_in = torch.cat((target_hidden, hidden_states), dim=1)
        kv = self.kv_proj(kv_in)
        k_raw, v_raw = kv.split(self.kv_dim, dim=-1)

        total_new = ctx_len + q_len
        k = self.k_norm(k_raw.view(bsz, total_new, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v_raw.view(bsz, total_new, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if ephemeral_noise_kv and hasattr(past_key_values, "update_ctx_and_attend_kv"):
            k_all, v_all = past_key_values.update_ctx_and_attend_kv(
                k[:, :, :ctx_len, :],
                v[:, :, :ctx_len, :],
                k[:, :, ctx_len:, :],
                v[:, :, ctx_len:, :],
                self.layer_idx,
            )
        else:
            k_all, v_all = past_key_values.update(k, v, self.layer_idx)

        # Fold G query heads into query-row dimension [B, H_kv, G*Q, D]:
        # executes hardware-fused SDPA directly over H_kv heads with zero KV repeat_interleave!
        if self.num_kv_groups > 1:
            q_folded = q.view(bsz, self.num_kv_heads, self.num_kv_groups, q_len, self.head_dim).reshape(
                bsz, self.num_kv_heads, self.num_kv_groups * q_len, self.head_dim
            )
            attn_out = F.scaled_dot_product_attention(q_folded, k_all, v_all, scale=self.scaling, is_causal=False)
            attn_out = attn_out.view(bsz, self.num_kv_heads, self.num_kv_groups, q_len, self.head_dim).reshape(
                bsz, self.num_heads, q_len, self.head_dim
            )
        else:
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, scale=self.scaling, is_causal=False)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


def fuse_draft_model_kv_projections(draft: MiniQwen3DFlashDraft, *, deepcopy_model: bool = True) -> MiniQwen3DFlashDraft:
    """Return a draft model whose attention layers use packed fused K/V projections."""
    model = copy.deepcopy(draft) if deepcopy_model else draft
    for layer in model.layers:
        if isinstance(layer.self_attn, DFlashAttention):
            layer.self_attn = FusedDraftAttentionAdapter(layer.self_attn)
    return model.eval()
