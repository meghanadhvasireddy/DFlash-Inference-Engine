"""Tests for full-stack Qwen3 target QKV+MLP fusion and fixed-shape StaticGraphTargetStep parity."""

from __future__ import annotations

import copy

import torch
from transformers import DynamicCache
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from dflash_engine.cuda_graph_engine import StaticGraphTargetStep, patch_hf_qwen3_target_qkv_and_mlp


def test_target_qkv_mlp_fusion_and_static_graph_step_exact_parity():
    torch.manual_seed(123)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    ref = Qwen3ForCausalLM(cfg).eval()
    opt = copy.deepcopy(ref).eval()

    n_attn, n_mlp = patch_hf_qwen3_target_qkv_and_mlp(opt)
    assert n_attn == 4 and n_mlp == 4

    graph_target = StaticGraphTargetStep(opt, target_layer_ids=(0, 2), max_cache_len=64, batch_size=1).eval()

    dc = DynamicCache(config=cfg)
    ids_pre = torch.tensor([[3, 11, 27, 42, 9, 15]])
    pos_pre = torch.arange(6).unsqueeze(0)
    slots_pre = torch.arange(6, dtype=torch.long)

    with torch.no_grad():
        o_ref = ref(ids_pre, position_ids=pos_pre, cache=dc, use_cache=True, output_hidden_states=True)
        logits_g, feat_g = graph_target(ids_pre, pos_pre, slots_pre, capture_features=True)
        feat_ref = torch.cat([o_ref.hidden_states[1], o_ref.hidden_states[3]], dim=-1)
        assert (o_ref.logits - logits_g).abs().max().item() < 1e-5
        assert (feat_ref - feat_g).abs().max().item() < 1e-5

        # Verify step (block_size=4)
        ids_v = torch.tensor([[18, 22, 31, 44]])
        pos_v = torch.arange(6, 10).unsqueeze(0)
        slots_v = torch.arange(6, 10, dtype=torch.long)
        o_ref2 = ref(ids_v, position_ids=pos_v, cache=dc, use_cache=True, output_hidden_states=True)
        logits_g2, feat_g2 = graph_target(ids_v, pos_v, slots_v, capture_features=True)
        feat_ref2 = torch.cat([o_ref2.hidden_states[1], o_ref2.hidden_states[3]], dim=-1)
        assert (o_ref2.logits - logits_g2).abs().max().item() < 1e-5
        assert (feat_ref2 - feat_g2).abs().max().item() < 1e-5

        # Rollback (accept 2 tokens -> next step starts at slot 8; overwrite slots 8..11!)
        dc.crop(-2)
        ids_v3 = torch.tensor([[55, 66, 77, 88]])
        pos_v3 = torch.arange(8, 12).unsqueeze(0)
        slots_v3 = torch.arange(8, 12, dtype=torch.long)
        o_ref3 = ref(ids_v3, position_ids=pos_v3, cache=dc, use_cache=True)
        logits_g3, _ = graph_target(ids_v3, pos_v3, slots_v3, capture_features=False)
        assert (o_ref3.logits - logits_g3).abs().max().item() < 1e-5

        # Also verify the fused-path (use_triton_fusion=True + kv_end_t) matches bit-close!
        kv_end = torch.tensor(12, dtype=torch.long)
        logits_g3_f, _ = graph_target(
            ids_v3, pos_v3, slots_v3, kv_end_t=kv_end, capture_features=False, use_triton_fusion=True, use_triton_attn=True
        )
        assert (o_ref3.logits - logits_g3_f).abs().max().item() < 1e-5
