"""Exactness tests verifying EVERY ablation rung (R0..R5) and the Speedrun engine
produce 100% token-for-token identical greedy outputs to autoregressive decoding and
upstream DFlash baseline — including under adaptive block sizing!"""

from __future__ import annotations

import torch

from dflash_engine.ablations import (
    ABLATION_RUNGS,
    AblationConfig,
    baseline_dflash_generate,
    make_toy_qwen3_dflash_pair,
    rejection_verify_gpu,
    run_ablation_generate,
)
from dflash_engine.adaptive import (
    EntropyRooflineController,
    EwmaAcceptanceController,
    FixedBlockController,
)
from dflash_engine.speedrun import SpeedrunConfig, SpeedrunDFlashEngine


def test_all_ablation_rungs_token_exact_against_ar_and_baseline():
    target, draft = make_toy_qwen3_dflash_pair(seed=101, vocab_size=256, hidden_size=128, intermediate_size=256)
    prompt = torch.tensor([[5, 19, 42, 77, 13, 91, 8, 64]], dtype=torch.long)

    # Pure autoregressive (block_size=1) ground truth
    ar_stats = baseline_dflash_generate(draft, target, prompt, max_new_tokens=32, block_size=1)
    # Upstream DFlash baseline (block_size=8)
    base_stats = baseline_dflash_generate(draft, target, prompt, max_new_tokens=32, block_size=8)

    assert base_stats.output_ids == ar_stats.output_ids, "Speculative DFlash must match AR greedy tokens!"
    assert base_stats.kv_alloc_count > 0 and base_stats.kv_crop_count > 0

    for rung in ABLATION_RUNGS:
        cfg = AblationConfig.from_rung(rung)
        res = run_ablation_generate(draft, target, prompt, max_new_tokens=32, config=cfg, block_size=8)
        assert res.output_ids == ar_stats.output_ids, f"Token mismatch at rung {rung}!"
        assert res.acceptance_lengths == base_stats.acceptance_lengths, f"Acceptance mismatch at {rung}!"
        if cfg.use_static_kv:
            assert res.kv_alloc_count == 0
            assert res.kv_crop_count == 0


def test_speedrun_engine_exact_with_fixed_and_adaptive_controllers():
    target, draft = make_toy_qwen3_dflash_pair(seed=202, vocab_size=256, hidden_size=128, intermediate_size=256)
    prompt = torch.tensor([[11, 22, 33, 44, 55, 66]], dtype=torch.long)

    ar = baseline_dflash_generate(draft, target, prompt, max_new_tokens=36, block_size=1)
    base = baseline_dflash_generate(draft, target, prompt, max_new_tokens=36, block_size=8)

    engine = SpeedrunDFlashEngine(target, draft, SpeedrunConfig(max_seq_len=256, max_block_size=16, use_compile=False, use_cuda_graphs=False))
    sr_fixed = engine.generate(prompt, max_new_tokens=36, block_size=8)
    assert sr_fixed.output_ids == ar.output_ids
    assert sr_fixed.acceptance_lengths == base.acceptance_lengths

    # Adaptive controllers change block sizes dynamically (including K=0 / B=1 drops) yet MUST stay 100% lossless!
    for ctrl in (FixedBlockController(4), EwmaAcceptanceController(), EntropyRooflineController(allow_k0=True)):
        eng_adapt = SpeedrunDFlashEngine(
            target,
            draft,
            SpeedrunConfig(max_seq_len=256, max_block_size=16, use_compile=False, use_cuda_graphs=False, adaptive_controller=ctrl),
        )
        res = eng_adapt.generate(prompt, max_new_tokens=36, block_size=16)
        assert res.output_ids == ar.output_ids, f"Adaptive controller {ctrl.name} corrupted greedy output!"


def test_rejection_sampling_zero_sync_matches_exact_distribution_properties():
    torch.manual_seed(7)
    vocab = 32
    gamma = 6
    # Identical target and draft distributions -> 100% acceptance probability for any uniform draw < 1
    p = torch.softmax(torch.randn(1, gamma + 1, vocab), dim=-1)
    q = p[:, :gamma, :].clone()
    draft_toks = torch.argmax(q, dim=-1)
    u = torch.full((1, gamma), 0.5)

    accepted, bonus = rejection_verify_gpu(draft_toks, p, q, uniform_draws=u)
    assert int(accepted.item()) == gamma
    assert 0 <= int(bonus.item()) < vocab

    # Zero target prob on first draft token -> accepted must be 0
    p_zero = p.clone()
    p_zero[0, 0, draft_toks[0, 0]] = 0.0
    p_zero[0, 0] = p_zero[0, 0] / p_zero[0, 0].sum()
    accepted2, bonus2 = rejection_verify_gpu(draft_toks, p_zero, q, uniform_draws=u)
    assert int(accepted2.item()) == 0
    assert int(bonus2.item()) != int(draft_toks[0, 0].item())
