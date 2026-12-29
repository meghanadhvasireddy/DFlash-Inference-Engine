"""Packed Qwen3 target and DFlash draft weight representations for the speedrun engine.

Mirrors `rapidtinyrec/speedrun/model.py`:
  - Target layers pack `[W_q; W_k; W_v]` -> `qkv_proj` and `[W_gate; W_up]` -> `gate_up_proj`
    (reducing 5 linear GEMMs per target layer to 2, and eliminating activation re-reads).
  - Target directly writes selected `target_layer_ids` hidden outputs into a pre-allocated
    context buffer without allocating a 37-element `all_hidden` tuple.
  - Draft layers pack `[W_k; W_v]` -> `kv_proj` + `[W_gate; W_up]` -> `gate_up_proj`,
    fuse QK-norm + RoPE + static-KV-arena writes via `kernels.fused_qk_norm_rope_kv_write`,
    and run folded-query-head non-causal attention via `kernels.dflash_block_attention`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ablations.baseline import MiniQwen3DFlashDraft, MiniQwen3Target, RMSNorm, apply_rotary_pos_emb
from ..ablations.static_kv_arena import StaticKVArena
from .kernels import dflash_block_attention, fused_qk_norm_rope_kv_write


class PackedTargetLayer(nn.Module):
    def __init__(self, src_layer: nn.Module, layer_idx: int):
        super().__init__()
        attn = src_layer.self_attn
        mlp = src_layer.mlp
        self.layer_idx = layer_idx
        self.num_heads = attn.num_heads
        self.num_kv_heads = attn.num_kv_heads
        self.head_dim = attn.head_dim
        self.num_kv_groups = attn.num_kv_groups
        self.scaling = attn.scaling
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.inter_dim = mlp.gate_proj.out_features

        self.input_layernorm = src_layer.input_layernorm
        self.post_attention_layernorm = src_layer.post_attention_layernorm
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.o_proj = attn.o_proj
        self.down_proj = mlp.down_proj

        dev = attn.q_proj.weight.device
        dt = attn.q_proj.weight.dtype

        # Packed QKV
        self.qkv_proj = nn.Linear(attn.q_proj.in_features, self.q_dim + 2 * self.kv_dim, bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            self.qkv_proj.weight[: self.q_dim].copy_(attn.q_proj.weight)
            self.qkv_proj.weight[self.q_dim : self.q_dim + self.kv_dim].copy_(attn.k_proj.weight)
            self.qkv_proj.weight[self.q_dim + self.kv_dim :].copy_(attn.v_proj.weight)

        # Packed Gate+Up
        self.gate_up_proj = nn.Linear(mlp.gate_proj.in_features, 2 * self.inter_dim, bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            self.gate_up_proj.weight[: self.inter_dim].copy_(mlp.gate_proj.weight)
            self.gate_up_proj.weight[self.inter_dim :].copy_(mlp.up_proj.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        kv_arena: StaticKVArena,
        causal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        x = self.input_layernorm(hidden_states)
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

        q = self.q_norm(q.view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(bsz, q_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k_all, v_all = kv_arena.update(k, v, self.layer_idx)

        if q_len == 1 and self.num_kv_groups > 1:
            # Fold query heads into sequence rows: zero KV expansion, hits fused SDPA directly.
            q_folded = q.view(bsz, self.num_kv_heads, self.num_kv_groups, self.head_dim)
            attn_out = F.scaled_dot_product_attention(q_folded, k_all, v_all, scale=self.scaling, is_causal=False)
            attn_out = attn_out.reshape(bsz, 1, self.q_dim)
        else:
            attn_out = self._sdpa(q, k_all, v_all, attn_mask=causal_mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.q_dim)

        h = hidden_states + self.o_proj(attn_out)

        gu = self.gate_up_proj(self.post_attention_layernorm(h))
        gate, up = gu.split(self.inter_dim, dim=-1)
        return h + self.down_proj(F.silu(gate) * up)

    def _sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if q.device.type == "cuda":
            try:
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, scale=self.scaling, is_causal=False, enable_gqa=(self.num_kv_groups > 1)
                )
            except TypeError:
                pass
        # On MPS / CPU, repeat_interleave hits Metal fused SDPA ~1.25x faster than enable_gqa fallback.
        k_rep = k.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else k
        v_rep = v.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else v
        return F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, scale=self.scaling, is_causal=False)


class PackedQwen3Target(nn.Module):
    """Weight-packed Qwen3 target capturing ONLY the selected `target_layer_ids`."""

    def __init__(self, src: MiniQwen3Target, target_layer_ids: tuple[int, ...]):
        super().__init__()
        self.vocab_size = src.vocab_size
        self.hidden_size = src.hidden_size
        self.num_hidden_layers = src.num_hidden_layers
        self.num_attention_heads = src.num_attention_heads
        self.num_key_value_heads = src.num_key_value_heads
        self.head_dim = src.head_dim
        self.target_layer_ids = tuple(target_layer_ids)
        self._capture_map = {lid: idx for idx, lid in enumerate(self.target_layer_ids)}

        self.embed_tokens = src.embed_tokens
        self.layers = nn.ModuleList([PackedTargetLayer(layer, i) for i, layer in enumerate(src.layers)])
        self.norm = src.norm
        self.rotary_emb = src.rotary_emb
        self.lm_head = src.lm_head

    @classmethod
    def from_target(cls, src: MiniQwen3Target, target_layer_ids: tuple[int, ...]) -> "PackedQwen3Target":
        dev = next(src.parameters()).device
        dt = next(src.parameters()).dtype
        return cls(src, target_layer_ids).to(device=dev, dtype=dt).eval()

    def forward_with_features(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_arena: StaticKVArena,
        *,
        logits_to_keep: int | None = None,
        capture_features: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.embed_tokens(input_ids)
        pos_emb = self.rotary_emb(h, position_ids)
        q_len = int(input_ids.shape[1])
        causal_mask: torch.Tensor | None = None
        if q_len > 1:
            kv_len = kv_arena.get_seq_length(0) + q_len
            q_pos = (kv_len - q_len) + torch.arange(q_len, device=h.device)[:, None]
            k_pos = torch.arange(kv_len, device=h.device)[None, :]
            causal_mask = (k_pos <= q_pos)[None, None]
        captured: list[torch.Tensor | None] = [None] * len(self.target_layer_ids)
        for i, layer in enumerate(self.layers):
            h = layer(h, pos_emb, kv_arena, causal_mask=causal_mask)
            if capture_features and i in self._capture_map:
                captured[self._capture_map[i]] = h
        h_norm = self.norm(h)
        if logits_to_keep is not None:
            h_norm = h_norm[:, -logits_to_keep:, :]
        logits = self.lm_head(h_norm)
        ctx_feat = torch.cat([c for c in captured if c is not None], dim=-1) if capture_features else None
        return logits, ctx_feat


class PackedDFlashLayer(nn.Module):
    def __init__(self, src_layer: nn.Module, layer_idx: int):
        super().__init__()
        attn = src_layer.self_attn
        mlp = src_layer.mlp
        self.layer_idx = layer_idx
        self.num_heads = attn.num_heads
        self.num_kv_heads = attn.num_kv_heads
        self.head_dim = attn.head_dim
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.inter_dim = mlp.gate_proj.out_features

        self.input_layernorm = src_layer.input_layernorm
        self.post_attention_layernorm = src_layer.post_attention_layernorm
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.q_proj = attn.q_proj
        self.o_proj = attn.o_proj
        self.down_proj = mlp.down_proj

        dev = attn.k_proj.weight.device
        dt = attn.k_proj.weight.dtype

        # Packed KV (single GEMM over [ctx; noise])
        self.kv_proj = nn.Linear(attn.k_proj.in_features, 2 * self.kv_dim, bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            self.kv_proj.weight[: self.kv_dim].copy_(attn.k_proj.weight)
            self.kv_proj.weight[self.kv_dim :].copy_(attn.v_proj.weight)

        # Packed Gate+Up
        self.gate_up_proj = nn.Linear(mlp.gate_proj.in_features, 2 * self.inter_dim, bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            self.gate_up_proj.weight[: self.inter_dim].copy_(mlp.gate_proj.weight)
            self.gate_up_proj.weight[self.inter_dim :].copy_(mlp.up_proj.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        kv_arena: StaticKVArena,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = target_hidden.shape[1]
        x = self.input_layernorm(hidden_states)

        q_raw = self.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim)
        kv_in = torch.cat((target_hidden, x), dim=1)
        kv = self.kv_proj(kv_in)
        k_raw, v_raw = kv.split(self.kv_dim, dim=-1)
        k_raw = k_raw.view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim)
        v_raw = v_raw.view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim)

        cos, sin = position_embeddings
        ctx_start = kv_arena.get_seq_length(self.layer_idx)
        q, total_kv_len = fused_qk_norm_rope_kv_write(
            q_raw,
            k_raw,
            v_raw,
            self.q_norm.weight,
            self.k_norm.weight,
            cos,
            sin,
            kv_arena.k_cache[self.layer_idx],
            kv_arena.v_cache[self.layer_idx],
            ctx_start,
            ctx_len,
            eps=self.q_norm.eps,
        )
        # Advance persistent draft KV length ONLY by ctx_len (noise KV is ephemeral!).
        kv_arena._layer_lens[self.layer_idx] = ctx_start + ctx_len

        attn_out = dflash_block_attention(
            q,
            kv_arena.k_cache[self.layer_idx],
            kv_arena.v_cache[self.layer_idx],
            total_kv_len,
            scale=self.scaling,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.q_dim)
        h = hidden_states + self.o_proj(attn_out)

        gu = self.gate_up_proj(self.post_attention_layernorm(h))
        gate, up = gu.split(self.inter_dim, dim=-1)
        return h + self.down_proj(F.silu(gate) * up)


class PackedDFlashDraft(nn.Module):
    """Weight-packed, kernel-fused DFlash drafter."""

    def __init__(self, src: MiniQwen3DFlashDraft):
        super().__init__()
        self.hidden_size = src.hidden_size
        self.num_hidden_layers = src.num_hidden_layers
        self.num_attention_heads = src.num_attention_heads
        self.num_key_value_heads = src.num_key_value_heads
        self.head_dim = src.head_dim
        self.target_layer_ids = src.target_layer_ids
        self.block_size = src.block_size
        self.mask_token_id = src.mask_token_id

        self.fc = src.fc
        self.hidden_norm = src.hidden_norm
        self.layers = nn.ModuleList([PackedDFlashLayer(layer, i) for i, layer in enumerate(src.layers)])
        self.norm: RMSNorm = src.norm
        self.rotary_emb = src.rotary_emb

    @classmethod
    def from_draft(cls, src: MiniQwen3DFlashDraft) -> "PackedDFlashDraft":
        dev = next(src.parameters()).device
        dt = next(src.parameters()).dtype
        return cls(src).to(device=dev, dtype=dt).eval()

    def forward(
        self,
        noise_embedding: torch.Tensor,
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
        kv_arena: StaticKVArena,
    ) -> torch.Tensor:
        h = noise_embedding
        ctx = self.hidden_norm(self.fc(target_hidden))
        pos_emb = self.rotary_emb(h, position_ids)
        for layer in self.layers:
            h = layer(h, ctx, pos_emb, kv_arena)
        return self.norm(h)
