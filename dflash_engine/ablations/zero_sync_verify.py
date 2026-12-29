"""Ablation 04: Zero-host-sync GPU-resident speculative verification & acceptance commit.

Upstream `z-lab/dflash/dflash/model.py` calls `.item()` twice per step:
  1. `acceptance_length = (...).sum(dim=1)[0].item()`
  2. `stop_indices[0].item()`
Each `.item()` forces a full CPU-GPU stream synchronization barrier, exposing host
Python latency and breaking CUDA-graph continuity.

This module implements:
- `greedy_verify_gpu`: pure tensor greedy verification returning 0-D device tensors
  `(accepted_count, bonus_token, committed_tokens, hit_eos)` with ZERO `.item()` calls.
- `rejection_verify_gpu`: pure tensor speculative rejection sampling for T > 0.
- `ZeroSyncVerifyBuffer`: device-resident output buffer + masked scatter commit so
  output tokens and EOS flags accumulate on-device and only sync at configurable
  intervals or at sequence completion.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def greedy_verify_gpu(
    draft_block_ids: torch.Tensor,
    target_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-host-sync greedy verification for a single block `[1, B]`.

    Args:
        draft_block_ids: `[1, B]` where index 0 is the anchor token and `[1:]` are
            the `B - 1` proposed draft tokens.
        target_logits: `[1, B, V]` logits produced by verifying `draft_block_ids`.

    Returns:
        accepted: 0-D int64 tensor in `[0, B - 1]` (number of accepted draft tokens).
        bonus: 0-D int64 tensor (next clean anchor token from target posterior).
    """
    posterior = torch.argmax(target_logits, dim=-1)  # [1, B]
    if draft_block_ids.shape[1] <= 1:
        zero = torch.zeros((), dtype=torch.long, device=draft_block_ids.device)
        return zero, posterior[0, 0]

    matches = (draft_block_ids[:, 1:] == posterior[:, :-1]).to(torch.int64)
    accepted = matches.cumprod(dim=1).sum(dim=1)[0]
    bonus = posterior[0].gather(0, accepted.unsqueeze(0)).squeeze(0)
    return accepted, bonus


def rejection_verify_gpu(
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    *,
    uniform_draws: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-host-sync lossless rejection sampling (Leviathan et al., 2023; DFlash).

    Args:
        draft_tokens: `[1, gamma]` proposed token IDs.
        target_probs: `[1, gamma + 1, V]` target probability distributions.
        draft_probs: `[1, gamma, V]` draft probability distributions.
        uniform_draws: optional `[1, gamma]` uniform(0, 1) draws for deterministic tests.

    Returns:
        accepted: 0-D int64 tensor in `[0, gamma]`.
        bonus: 0-D int64 tensor sampled from residual or final target distribution.
    """
    gamma = draft_tokens.shape[1]
    device = draft_tokens.device
    p = target_probs[:, :gamma].gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
    q = draft_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
    u = torch.rand_like(q) if uniform_draws is None else uniform_draws

    accept_mask = (u * q < p).to(torch.int64)
    accepted = accept_mask.cumprod(dim=-1).sum(dim=-1)[0]  # 0-D in [0, gamma]

    # Select row `accepted` without Python branching:
    # For accepted < gamma, residual = clamp(p_a - q_a, min=0) normalized;
    # For accepted == gamma, use target_probs[0, gamma].
    idx_clamped = accepted.clamp(max=gamma - 1)
    p_row = target_probs[0, idx_clamped]
    q_row = draft_probs[0, idx_clamped]
    residual = (p_row - q_row).clamp_min(0.0)
    res_sum = residual.sum()
    residual = torch.where(res_sum > 0, residual / res_sum.clamp_min(1e-30), p_row)

    all_accepted = accepted == gamma
    bonus_dist = torch.where(all_accepted, target_probs[0, gamma], residual)
    bonus = torch.multinomial(bonus_dist.unsqueeze(0), 1)[0, 0]
    return accepted, bonus


class ZeroSyncVerifyBuffer:
    """Device-resident token commit ring avoiding per-step host reads."""

    def __init__(
        self,
        max_length: int,
        mask_token_id: int,
        stop_token_ids: list[int] | None,
        device: torch.device,
    ):
        self.max_length = max_length
        self.mask_token_id = mask_token_id
        self.output_ids = torch.full((1, max_length + 1), mask_token_id, dtype=torch.long, device=device)
        self.stop_tokens = (
            torch.tensor(stop_token_ids, dtype=torch.long, device=device)
            if stop_token_ids
            else None
        )
        self.stopped = torch.zeros((), dtype=torch.bool, device=device)
        self._idx_pool = torch.arange(64, dtype=torch.long, device=device)

    def commit_step(
        self,
        start: int,
        block_ids: torch.Tensor,
        accepted: torch.Tensor,
        bonus: torch.Tensor,
        verify_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write accepted tokens + bonus into `output_ids` using pre-allocated indices (no sync)."""
        max_write = min(verify_size, self.max_length - start)
        write_len = min(verify_size + 1, self.max_length + 1 - start)
        idx = self._idx_pool[:write_len]
        # Copy block_ids + bonus into output slice with masked overwrite (no torch.arange alloc)
        dest_slice = self.output_ids[0, start : start + write_len]
        block_part = block_ids[0, : min(verify_size, write_len)]
        if write_len > verify_size:
            cand = torch.cat((block_part, bonus.unsqueeze(0)), dim=0)
        else:
            cand = block_part
        merged = torch.where(idx == (accepted + 1), bonus, cand)
        dest_slice.copy_(torch.where(idx <= (accepted + 1), merged, dest_slice))

        max_prod = self.max_length - start - 1
        produced = (accepted + 1).clamp(max=max_prod)

        if self.stop_tokens is not None and write_len > 1:
            offs = self._idx_pool[:max_write]
            cand_new = self.output_ids[0, start + 1 : start + 1 + max_write]
            valid_new = offs < produced
            is_stop = torch.isin(cand_new, self.stop_tokens) & valid_new
            has_stop = is_stop.any()
            sentinel = torch.full_like(offs, max_write)
            first_stop = torch.where(is_stop, offs, sentinel).min()
            produced = torch.where(has_stop, first_stop + 1, produced)
            self.stopped = self.stopped | has_stop

        return produced, self.stopped
