"""Faithful PyTorch reference implementation of DFlash (z-lab/dflash semantics).

Provides:
1. Exact Qwen3-style target and DFlash block-diffusion draft models (usable both
   with full HuggingFace Qwen3-8B / z-lab/Qwen3-8B-DFlash-b16 weights and with
   compact deterministic Qwen3-architecture models for local Apple Silicon / CI
   exactness and latency testing).
2. `baseline_dflash_generate`: replicates every structural characteristic of
   upstream `z-lab/dflash/dflash/model.py` (`output_hidden_states=True`,
   DynamicCache concat+crop, 4 separate K/V projections, per-step `.item()` syncs).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _now(device: torch.device) -> float:
    _sync_device(device)
    return time.perf_counter()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DFlash RoPE convention: q uses the last q_len positions of cos/sin; k uses all."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_position_embeddings: int = 40960, theta: float = 1_000_000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, S]
        freqs = torch.einsum("bs,d->bsd", position_ids.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class ReferenceDynamicCache:
    """Faithful model of HF DynamicCache concat + crop behavior from z-lab/dflash."""

    def __init__(self, num_layers: int):
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers
        self.alloc_count: int = 0
        self.crop_count: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        k = self.keys[layer_idx]
        return 0 if k is None else int(k.shape[-2])

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.alloc_count += 1
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k.clone()
            self.values[layer_idx] = v.clone()
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k], dim=-2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], v], dim=-2)
        return self.keys[layer_idx], self.values[layer_idx]

    def crop(self, max_length: int) -> None:
        self.crop_count += 1
        for i in range(len(self.keys)):
            if self.keys[i] is not None:
                self.keys[i] = self.keys[i][..., :max_length, :].contiguous()
                self.values[i] = self.values[i][..., :max_length, :].contiguous()


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.num_kv_groups = num_attention_heads // num_key_value_heads
        self.scaling = head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Any,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k_all, v_all = past_key_values.update(k, v, self.layer_idx)

        kv_len = k_all.shape[-2]
        if self.num_kv_groups > 1:
            k_rep = k_all.repeat_interleave(self.num_kv_groups, dim=1)
            v_rep = v_all.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        if q_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, scale=self.scaling, is_causal=False)
        else:
            q_pos = (kv_len - q_len) + torch.arange(q_len, device=q.device)[:, None]
            k_pos = torch.arange(kv_len, device=q.device)[None, :]
            mask = k_pos <= q_pos
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=mask[None, None], scale=self.scaling
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size, num_attention_heads, num_key_value_heads, head_dim, layer_idx, rms_norm_eps
        )
        self.mlp = SwiGLUMLP(hidden_size, intermediate_size)
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Any,
    ) -> torch.Tensor:
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states), position_embeddings, past_key_values)
        return h + self.mlp(self.post_attention_layernorm(h))


class MiniQwen3Target(nn.Module):
    """Exact Qwen3 architecture usable at any scale (toy for local CI/MPS or full 8B)."""

    def __init__(
        self,
        vocab_size: int = 1024,
        hidden_size: int = 256,
        intermediate_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int = 32,
        max_position_embeddings: int = 4096,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_attention_heads,
                    num_key_value_heads,
                    head_dim,
                    i,
                    rms_norm_eps,
                )
                for i in range(num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(head_dim, max_position_embeddings, rope_theta)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Any,
        output_hidden_states: bool = False,
        logits_to_keep: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        h = self.embed_tokens(input_ids)
        pos_emb = self.rotary_emb(h, position_ids)
        all_hidden = [h] if output_hidden_states else None
        for layer in self.layers:
            h = layer(h, pos_emb, past_key_values)
            if output_hidden_states:
                all_hidden.append(h)
        h = self.norm(h)
        if logits_to_keep is not None:
            h = h[:, -logits_to_keep:, :]
        logits = self.lm_head(h)
        return logits, (tuple(all_hidden) if all_hidden is not None else None)


class DFlashAttention(nn.Module):
    """Exact upstream z-lab/dflash attention with 4 separate K/V projections + cat."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.num_kv_groups = num_attention_heads // num_key_value_heads
        self.scaling = head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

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
        k_ctx = self.k_proj(target_hidden)
        k_noise = self.k_proj(hidden_states)
        v_ctx = self.v_proj(target_hidden)
        v_noise = self.v_proj(hidden_states)

        k = torch.cat([k_ctx, k_noise], dim=1).view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim)
        v = torch.cat([v_ctx, v_noise], dim=1).view(bsz, ctx_len + q_len, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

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

        if self.num_kv_groups > 1:
            k_rep = k_all.repeat_interleave(self.num_kv_groups, dim=1)
            v_rep = v_all.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        # DFlash draft attention is full bidirectional over [ctx_kv; noise_kv] (is_causal=False).
        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, scale=self.scaling, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class DFlashDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        layer_idx: int,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.self_attn = DFlashAttention(
            hidden_size, num_attention_heads, num_key_value_heads, head_dim, layer_idx, rms_norm_eps
        )
        self.mlp = SwiGLUMLP(hidden_size, intermediate_size)
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Any,
        ephemeral_noise_kv: bool = False,
    ) -> torch.Tensor:
        h = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            target_hidden,
            position_embeddings,
            past_key_values,
            ephemeral_noise_kv=ephemeral_noise_kv,
        )
        return h + self.mlp(self.post_attention_layernorm(h))


class MiniQwen3DFlashDraft(nn.Module):
    """Exact DFlash 5-layer block-diffusion draft architecture."""

    def __init__(
        self,
        hidden_size: int = 256,
        intermediate_size: int = 768,
        num_hidden_layers: int = 5,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int = 32,
        target_layer_ids: tuple[int, ...] = (1, 3, 5, 7, 9),
        block_size: int = 16,
        mask_token_id: int = 0,
        max_position_embeddings: int = 4096,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.target_layer_ids = tuple(target_layer_ids)
        self.block_size = block_size
        self.mask_token_id = mask_token_id

        self.fc = nn.Linear(len(self.target_layer_ids) * hidden_size, hidden_size, bias=False)
        self.hidden_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                DFlashDecoderLayer(
                    hidden_size,
                    intermediate_size,
                    num_attention_heads,
                    num_key_value_heads,
                    head_dim,
                    i,
                    rms_norm_eps,
                )
                for i in range(num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(head_dim, max_position_embeddings, rope_theta)

    def forward(
        self,
        noise_embedding: torch.Tensor,
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Any,
        ephemeral_noise_kv: bool = False,
    ) -> torch.Tensor:
        h = noise_embedding
        ctx = self.hidden_norm(self.fc(target_hidden))
        pos_emb = self.rotary_emb(h, position_ids)
        for layer in self.layers:
            h = layer(h, ctx, pos_emb, past_key_values, ephemeral_noise_kv=ephemeral_noise_kv)
        return self.norm(h)


def make_toy_qwen3_dflash_pair(
    *,
    seed: int = 1234,
    vocab_size: int = 512,
    hidden_size: int = 256,
    intermediate_size: int = 768,
    num_target_layers: int = 12,
    num_draft_layers: int = 5,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 2,
    block_size: int = 16,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[MiniQwen3Target, MiniQwen3DFlashDraft]:
    """Build a deterministic Qwen3 + DFlash pair for exactness & local ablation benchmarks."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    head_dim = hidden_size // num_attention_heads
    target_layer_ids = tuple(
        round(1 + i * (num_target_layers - 4) / max(num_draft_layers - 1, 1))
        for i in range(num_draft_layers)
    )
    target = MiniQwen3Target(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_target_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
    )
    draft = MiniQwen3DFlashDraft(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_draft_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        target_layer_ids=target_layer_ids,
        block_size=block_size,
        mask_token_id=vocab_size - 1,
    )
    with torch.no_grad():
        for p in list(target.parameters()) + list(draft.parameters()):
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.04)
            else:
                p.fill_(1.0)
    return target.to(device=device, dtype=dtype).eval(), draft.to(device=device, dtype=dtype).eval()


@dataclass
class StepStats:
    output_ids: list[int]
    num_input_tokens: int
    num_output_tokens: int
    prefill_s: float
    decode_s: float
    acceptance_lengths: list[int]
    block_sizes_used: list[int]
    kv_alloc_count: int = 0
    kv_crop_count: int = 0
    host_sync_count: int = 0
    variant: str = "baseline"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def tpot_ms(self) -> float:
        return (self.decode_s / max(self.num_output_tokens, 1)) * 1000.0

    @property
    def throughput_tps(self) -> float:
        return self.num_output_tokens / max(self.decode_s, 1e-9)

    @property
    def mean_acceptance_length(self) -> float:
        return sum(self.acceptance_lengths) / max(len(self.acceptance_lengths), 1)


@torch.inference_mode()
def baseline_dflash_generate(
    draft: MiniQwen3DFlashDraft,
    target: MiniQwen3Target,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    stop_token_ids: list[int] | None = None,
    block_size: int | None = None,
    temperature: float = 0.0,
) -> StepStats:
    """Faithful baseline replicating upstream z-lab/dflash/dflash/model.py."""
    device = input_ids.device
    num_input_tokens = int(input_ids.shape[1])
    max_length = num_input_tokens + max_new_tokens
    bs = draft.block_size if block_size is None else block_size

    output_ids = torch.full((1, max_length + 1), draft.mask_token_id, dtype=torch.long, device=device)
    position_ids = torch.arange(max_length + 1, device=device).unsqueeze(0)

    target_cache = ReferenceDynamicCache(target.num_hidden_layers)
    draft_cache = ReferenceDynamicCache(draft.num_hidden_layers)

    t0 = _now(device)
    logits, all_hidden = target(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=target_cache,
        output_hidden_states=bs > 1,
        logits_to_keep=1,
    )
    output_ids[:, :num_input_tokens] = input_ids
    first_tok = torch.argmax(logits, dim=-1) if temperature <= 0 else torch.multinomial(
        F.softmax(logits[:, -1].float() / temperature, dim=-1), 1
    )
    output_ids[:, num_input_tokens : num_input_tokens + 1] = first_tok
    if bs > 1:
        assert all_hidden is not None
        target_hidden = torch.cat([all_hidden[lid + 1] for lid in draft.target_layer_ids], dim=-1)
    else:
        target_hidden = None
    target_cache.crop(num_input_tokens)
    prefill_s = _now(device) - t0

    t_dec = _now(device)
    start = num_input_tokens
    acceptance_lengths: list[int] = []
    block_sizes_used: list[int] = []
    host_syncs = 0
    stop_set = set(stop_token_ids or [])

    stopped = int(output_ids[0, start].item()) in stop_set
    host_syncs += 1

    while start + 1 < max_length and not stopped:
        verify_size = min(bs, max_length - start)
        block_sizes_used.append(verify_size)
        block_ids = output_ids[:, start : start + verify_size].clone()
        block_pos = position_ids[:, start : start + verify_size]

        if verify_size > 1:
            assert target_hidden is not None
            noise_emb = F.embedding(block_ids, target.get_input_embeddings().weight)
            draft_pos = position_ids[:, start - target_hidden.shape[1] : start + verify_size]
            draft_h = draft(
                noise_embedding=noise_emb,
                target_hidden=target_hidden,
                position_ids=draft_pos,
                past_key_values=draft_cache,
                ephemeral_noise_kv=False,
            )[:, 1 - verify_size :, :]
            draft_cache.crop(start)
            draft_logits = target.lm_head(draft_h)
            block_ids[:, 1:] = torch.argmax(draft_logits, dim=-1)

        logits, all_hidden = target(
            block_ids,
            position_ids=block_pos,
            past_key_values=target_cache,
            output_hidden_states=verify_size > 1,
        )
        posterior = torch.argmax(logits, dim=-1)
        if verify_size > 1:
            matches = (block_ids[:, 1:] == posterior[:, :-1]).to(torch.int32).cumprod(dim=1)
            accepted = int(matches.sum(dim=1)[0].item())
            host_syncs += 1
        else:
            accepted = 0
        bonus = posterior[0, accepted]

        output_ids[:, start : start + accepted + 1] = block_ids[:, : accepted + 1]
        output_ids[0, start + accepted + 1] = bonus
        produced = min(accepted + 1, max_length - start - 1)

        if stop_set:
            produced_tokens = output_ids[0, start + 1 : start + produced + 1].tolist()
            host_syncs += 1
            for idx, tok in enumerate(produced_tokens):
                if tok in stop_set:
                    produced = idx + 1
                    stopped = True
                    break

        start += produced
        target_cache.crop(start)
        acceptance_lengths.append(produced)
        if verify_size > 1:
            assert all_hidden is not None
            target_hidden = torch.cat(
                [all_hidden[lid + 1][:, :produced, :] for lid in draft.target_layer_ids], dim=-1
            )

    final_ids = output_ids[0, : min(start + 1, max_length)].tolist()
    decode_s = _now(device) - t_dec
    return StepStats(
        output_ids=final_ids,
        num_input_tokens=num_input_tokens,
        num_output_tokens=len(final_ids) - num_input_tokens,
        prefill_s=prefill_s,
        decode_s=decode_s,
        acceptance_lengths=acceptance_lengths,
        block_sizes_used=block_sizes_used,
        kv_alloc_count=target_cache.alloc_count + draft_cache.alloc_count,
        kv_crop_count=target_cache.crop_count + draft_cache.crop_count,
        host_sync_count=host_syncs,
        variant="r0_baseline",
    )
