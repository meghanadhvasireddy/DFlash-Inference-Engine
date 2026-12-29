"""Kernel numerical parity tests for fused QK-norm+RoPE+KV-write, folded block attention, and greedy verify."""

from __future__ import annotations

import torch

from dflash_engine.speedrun.kernels import (
    greedy_verify_kernel,
    self_check_kernels,
)


def test_kernel_reference_parity_cpu_fp32():
    res = self_check_kernels(device="cpu", dtype=torch.float32)
    assert res["max_q_err"] < 1e-6
    assert res["max_k_arena_err"] < 1e-6
    assert res["max_attn_err"] < 1e-5


def test_kernel_reference_parity_mps_if_available():
    if not torch.backends.mps.is_available():
        return
    res = self_check_kernels(device="mps", dtype=torch.float32)
    assert res["max_q_err"] < 1e-5
    assert res["max_k_arena_err"] < 1e-5
    assert res["max_attn_err"] < 1e-4


def test_greedy_verify_kernel_edge_cases():
    # All match
    block = torch.tensor([[10, 20, 30, 40]])
    post = torch.tensor([[20, 30, 40, 50]])
    acc, bonus = greedy_verify_kernel(block, post)
    assert int(acc.item()) == 3
    assert int(bonus.item()) == 50

    # First mismatch
    post2 = torch.tensor([[99, 30, 40, 50]])
    acc2, bonus2 = greedy_verify_kernel(block, post2)
    assert int(acc2.item()) == 0
    assert int(bonus2.item()) == 99

    # Middle mismatch
    post3 = torch.tensor([[20, 88, 40, 50]])
    acc3, bonus3 = greedy_verify_kernel(block, post3)
    assert int(acc3.item()) == 1
    assert int(bonus3.item()) == 88

    # Block size 1
    acc4, bonus4 = greedy_verify_kernel(torch.tensor([[10]]), torch.tensor([[77]]))
    assert int(acc4.item()) == 0
    assert int(bonus4.item()) == 77
