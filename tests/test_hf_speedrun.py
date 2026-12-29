"""Unit tests for the real-HF Qwen3 / DFlash speedrun adapter (`HFStaticKVCache`, fused KV & MLP)."""

from __future__ import annotations

import copy

import torch

from dflash_engine.ablations import make_toy_qwen3_dflash_pair
from dflash_engine.hf_speedrun import (
    HFStaticKVCache,
    patch_hf_dflash_draft_fused,
    patch_hf_mlp_gate_up,
)


def test_hf_static_kv_cache_update_and_crop():
    cache = HFStaticKVCache(num_layers=4, batch_size=1, num_kv_heads=2, max_cache_len=64, head_dim=16, device=torch.device("cpu"), dtype=torch.float32)
    k1 = torch.randn(1, 2, 10, 16)
    v1 = torch.randn(1, 2, 10, 16)
    k_all, v_all = cache.update(k1, v1, 0)
    assert k_all.shape == (1, 2, 10, 16)
    assert cache.get_seq_length(0) == 10

    k2 = torch.randn(1, 2, 5, 16)
    v2 = torch.randn(1, 2, 5, 16)
    k_all2, _ = cache.update(k2, v2, 0)
    assert k_all2.shape == (1, 2, 15, 16)

    # Positive crop
    cache.crop(12)
    assert cache.get_seq_length(0) == 12
    # Negative relative crop (HF DynamicCache style)
    cache.crop(-2)
    assert cache.get_seq_length(0) == 10


def test_hf_fused_mlp_and_draft_attention_exact_parity():
    _, draft = make_toy_qwen3_dflash_pair(seed=99, vocab_size=128, hidden_size=128, intermediate_size=256)
    fused = copy.deepcopy(draft).eval()

    n_mlp = patch_hf_mlp_gate_up(fused)
    n_attn = patch_hf_dflash_draft_fused(fused)
    assert n_mlp == draft.num_hidden_layers
    assert n_attn == draft.num_hidden_layers

    # Verify exact numerical parity on a single draft layer step with HFStaticKVCache
    bsz, ctx_len, q_len = 1, 7, 16
    x = torch.randn(bsz, q_len, draft.hidden_size)
    ctx = torch.randn(bsz, ctx_len, draft.hidden_size)
    pos_ids = torch.arange(ctx_len + q_len).unsqueeze(0)
    pos_emb = draft.rotary_emb(x, pos_ids)

    c_ref = HFStaticKVCache(draft.num_hidden_layers, 1, draft.num_key_value_heads, 64, draft.head_dim, device=torch.device("cpu"), dtype=torch.float32)
    c_opt = HFStaticKVCache(draft.num_hidden_layers, 1, draft.num_key_value_heads, 64, draft.head_dim, device=torch.device("cpu"), dtype=torch.float32)

    with torch.no_grad():
        y_ref = draft.layers[0].self_attn(x, ctx, pos_emb, c_ref)
        y_opt, _ = fused.layers[0].self_attn(x, ctx, pos_emb, past_key_values=c_opt)

        m_ref = draft.layers[0].mlp(x)
        m_opt = fused.layers[0].mlp(x)

    assert (y_ref - y_opt).abs().max().item() < 1e-5
    assert (m_ref - m_opt).abs().max().item() < 1e-5
    # Fused draft cache must advance ONLY by ctx_len (zero noise pollution!)
    assert c_opt.get_seq_length(0) == ctx_len
