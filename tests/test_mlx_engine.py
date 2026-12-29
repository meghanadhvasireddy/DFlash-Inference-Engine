"""Tests for Apple Silicon MLX fused K/V draft attention parity (skipped on non-MLX hosts)."""

from __future__ import annotations

import pytest

from dflash_engine.speedrun.mlx_engine import (
    fuse_mlx_draft_attention,
    is_mlx_available,
    run_mlx_fused_attention_step,
)

pytestmark = pytest.mark.skipif(not is_mlx_available(), reason="MLX not installed on this host")


def test_mlx_fused_kv_attention_exact_parity():
    import mlx.core as mx
    from mlx import nn
    from mlx_lm.models.cache import KVCache
    from mlx_lm.models.rope_utils import initialize_rope

    class ToyMLXAttn(nn.Module):
        def __init__(self, dim=128, n_heads=8, n_kv_heads=2, head_dim=16):
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.scale = head_dim**-0.5
            self.is_sliding = False
            self.sliding_window = None
            self.is_causal = False
            self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
            self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
            self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
            self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)

        def __call__(self, x, x_ctx, rope, cache):
            B, L, _ = x.shape
            S = x_ctx.shape[1]
            queries = self.q_norm(self.q_proj(x).reshape(B, L, self.n_heads, -1)).transpose(0, 2, 1, 3)
            ctx_k = self.k_norm(self.k_proj(x_ctx).reshape(B, S, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
            ctx_v = self.v_proj(x_ctx).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            prop_k = self.k_norm(self.k_proj(x).reshape(B, L, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
            prop_v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            queries = rope(queries, offset=cache.offset + S)
            ctx_k = rope(ctx_k, offset=cache.offset)
            prop_k = rope(prop_k, offset=cache.offset + S)
            keys, values = cache.update_and_fetch(ctx_k, ctx_v)
            keys = mx.concatenate([keys, prop_k], axis=2)
            values = mx.concatenate([values, prop_v], axis=2)
            out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=self.scale, mask=None)
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    class ToyWrapper:
        def __init__(self, attn):
            self.layers = [type("L", (), {"self_attn": attn})()]

    mx.random.seed(42)
    attn = ToyMLXAttn()
    rope = initialize_rope(dims=16, base=1_000_000.0, traditional=False, max_position_embeddings=2048)
    x = mx.random.normal((1, 16, 128))
    x_ctx = mx.random.normal((1, 9, 128))

    c_ref = KVCache()
    c_opt = KVCache()
    y_ref = attn(x, x_ctx, rope, c_ref)
    mx.eval(y_ref)

    n_fused = fuse_mlx_draft_attention(ToyWrapper(attn))
    assert n_fused == 1
    y_opt = run_mlx_fused_attention_step(attn, x, x_ctx, rope, c_opt)
    mx.eval(y_opt)

    max_err = float(mx.max(mx.abs(y_ref - y_opt)).item())
    assert max_err < 1e-5, f"MLX fused KV attention drift: {max_err}"
    assert c_ref.offset == c_opt.offset
