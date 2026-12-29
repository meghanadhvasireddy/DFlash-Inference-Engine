"""Tests for DFlash §5.5.4 adaptive block-size controllers, roofline cost model, and simulator."""

from __future__ import annotations

from dflash_engine.adaptive import (
    HARDWARE_PROFILES,
    EntropyRooflineController,
    EwmaAcceptanceController,
    RooflineCostModel,
    run_adaptive_policy_sweep,
)
from dflash_engine.adaptive.controller import expected_tau_from_alpha, invert_tau_to_alpha


def test_alpha_tau_roundtrip():
    for target_tau in (2.5, 4.24, 6.54, 7.87, 11.0):
        alpha = invert_tau_to_alpha(target_tau, 16)
        reconstructed = expected_tau_from_alpha(alpha, 16)
        assert abs(reconstructed - target_tau) < 1e-3


def test_roofline_controller_shrinks_block_at_high_concurrency():
    cm = RooflineCostModel(HARDWARE_PROFILES["h200_sxm"], speedrun_optimized=True)
    ctrl = EntropyRooflineController(cm, allow_k0=True)
    ctrl.reset(max_block_size=16)
    # Feed realistic MT-Bench-like acceptance (~3-4 tokens)
    for _ in range(8):
        ctrl.observe(accepted_tokens=4, block_size=16)

    b_c1 = ctrl.select_block_size(context_len=1024, concurrency=1)
    # Reset hysteresis by stepping at high concurrency C=64
    ctrl.hysteresis_margin = 0.0
    b_c64 = ctrl.select_block_size(context_len=1024, concurrency=64)
    assert b_c64 < b_c1, f"Expected smaller block at C=64 than C=1, got {b_c64} vs {b_c1}"


def test_ewma_controller_adapts_up_and_down():
    ctrl = EwmaAcceptanceController(min_dwell_steps=1)
    ctrl.reset(max_block_size=16)
    for _ in range(10):
        ctrl.observe(accepted_tokens=2, block_size=ctrl.select_block_size(context_len=512))
    low_b = ctrl.select_block_size(context_len=512)
    assert low_b <= 8

    for _ in range(12):
        cur = ctrl.select_block_size(context_len=512)
        ctrl.observe(accepted_tokens=cur, block_size=cur)
    high_b = ctrl.select_block_size(context_len=512)
    assert high_b > low_b


def test_simulator_sweep_shows_high_concurrency_gain_over_fixed16():
    rows = run_adaptive_policy_sweep(
        hardware_key="h200_sxm",
        tasks=("mt-bench",),
        concurrencies=(1, 64),
        context_lens=(1024,),
        num_requests=8,
        tokens_per_request=128,
    )
    adapt_c64 = [r for r in rows if r["policy"] == "roofline_adaptive" and r["concurrency"] == 64][0]
    assert adapt_c64["speedup_vs_fixed16"] > 1.05, (
        f"Roofline adaptive should beat fixed B=16 at high concurrency on MT-Bench: {adapt_c64}"
    )
