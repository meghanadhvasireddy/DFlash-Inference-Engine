"""Training-free adaptive block-size controllers for DFlash speculative decoding (Section 5.5.4).

Implements four controllers sharing a single lightweight interface:
  1. `FixedBlockController`: baseline static block_size (e.g., B=16).
  2. `EwmaAcceptanceController`: closed-loop EWMA over realized acceptance rate with
     CUDA-graph bucket snapping & hysteresis (zero training, O(1) overhead).
  3. `EntropyRooflineController`: principled 2D roofline optimizer maximizing
     `E[tau(B)] / (T_draft(B, C, L) + T_verify(B, C, L))` over discrete CUDA-graph
     buckets `B in {1, 2, 4, 8, 12, 16}` using an online position-hazard estimate
     blended with draft-token confidence/entropy.
  4. `DraftKVRetentionController`: wraps any adaptive controller with tier-edge
     draft-KV eviction when scheduled K drops to 0 (B=1) under high concurrency or
     long context, directly solving the memory-stranding bug in vLLM #65468.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch

from .cost_model import HARDWARE_PROFILES, RooflineCostModel

GRAPH_BLOCK_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 12, 16)


def expected_tau_from_alpha(alpha: float, block_size: int) -> float:
    """Expected accepted tokens (including bonus token) under geometric token match prob alpha.

    E[tau(B)] = 1 + sum_{k=1}^{B-1} alpha^k = (1 - alpha^B) / (1 - alpha)  (for alpha < 1).
    """
    if block_size <= 1:
        return 1.0
    a = max(0.0, min(alpha, 0.9999))
    if abs(1.0 - a) < 1e-6:
        return float(block_size)
    return (1.0 - (a**block_size)) / (1.0 - a)


def invert_tau_to_alpha(tau: float, block_size: int) -> float:
    """Numerically invert E[tau(B)] = (1 - alpha^B)/(1 - alpha) -> alpha in [0, 1]."""
    if block_size <= 1 or tau <= 1.0001:
        return 0.0
    if tau >= block_size - 1e-4:
        return 0.995
    lo, hi = 0.0, 0.999
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if expected_tau_from_alpha(mid, block_size) < tau:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class AdaptiveBlockController(ABC):
    name: str = "base"

    @abstractmethod
    def reset(self, max_block_size: int = 16) -> None:
        ...

    @abstractmethod
    def select_block_size(self, *, context_len: int, concurrency: int = 1) -> int:
        ...

    @abstractmethod
    def observe(
        self,
        *,
        accepted_tokens: int,
        block_size: int,
        draft_confidences: torch.Tensor | None = None,
    ) -> None:
        ...


class FixedBlockController(AdaptiveBlockController):
    def __init__(self, block_size: int = 16):
        self.fixed_block_size = block_size
        self.max_block_size = block_size
        self.name = f"fixed_b{block_size}"

    def reset(self, max_block_size: int = 16) -> None:
        self.max_block_size = max_block_size

    def select_block_size(self, *, context_len: int, concurrency: int = 1) -> int:
        return min(self.fixed_block_size, self.max_block_size)

    def observe(
        self,
        *,
        accepted_tokens: int,
        block_size: int,
        draft_confidences: torch.Tensor | None = None,
    ) -> None:
        return None


class EwmaAcceptanceController(AdaptiveBlockController):
    """Lightweight realized-tau EWMA controller snapped to CUDA-graph buckets."""

    def __init__(
        self,
        *,
        buckets: tuple[int, ...] = (2, 4, 8, 12, 16),
        ewma_decay: float = 0.75,
        headroom: float = 1.6,
        min_dwell_steps: int = 2,
    ):
        self.buckets = tuple(sorted(buckets))
        self.ewma_decay = ewma_decay
        self.headroom = headroom
        self.min_dwell_steps = min_dwell_steps
        self.name = "ewma_adaptive"
        self.reset()

    def reset(self, max_block_size: int = 16) -> None:
        self.max_block_size = max_block_size
        self.ewma_tau = float(min(8, max_block_size))
        self.current_bucket = self._snap(min(16, max_block_size))
        self.dwell = 0

    def _snap(self, target_b: float) -> int:
        valid = [b for b in self.buckets if b <= self.max_block_size]
        if not valid:
            return max(1, self.max_block_size)
        for b in valid:
            if b >= target_b:
                return b
        return valid[-1]

    def select_block_size(self, *, context_len: int, concurrency: int = 1) -> int:
        return min(self.current_bucket, self.max_block_size)

    def observe(
        self,
        *,
        accepted_tokens: int,
        block_size: int,
        draft_confidences: torch.Tensor | None = None,
    ) -> None:
        # Avoid capping EWMA downward when full block was accepted (upward probe!).
        effective_obs = float(accepted_tokens)
        if accepted_tokens >= block_size and block_size < self.max_block_size:
            effective_obs = float(block_size) * 1.35
        self.ewma_tau = self.ewma_decay * self.ewma_tau + (1.0 - self.ewma_decay) * effective_obs

        desired = self._snap(self.ewma_tau * self.headroom)
        if desired != self.current_bucket:
            self.dwell += 1
            if self.dwell >= self.min_dwell_steps:
                self.current_bucket = desired
                self.dwell = 0
        else:
            self.dwell = 0


class EntropyRooflineController(AdaptiveBlockController):
    """Principled training-free 2D-roofline + confidence-calibrated adaptive block controller.

    At every step, chooses:
        B* = argmin_{B in buckets} (T_draft(B, C, L) + T_verify(B, C, L)) / E[tau(B; alpha_hat)]
    where `alpha_hat` blends:
      - realized step acceptance probability inverted from EWMA acceptance length, and
      - draft-model confidence calibration (when draft softmax probabilities are available),
      - optional periodic upward exploration probe so recovery from low-tau phases is fast.
    """

    def __init__(
        self,
        cost_model: RooflineCostModel | None = None,
        *,
        buckets: tuple[int, ...] = GRAPH_BLOCK_BUCKETS,
        ewma_decay: float = 0.72,
        confidence_weight: float = 0.20,
        hysteresis_margin: float = 0.03,
        probe_interval: int = 16,
        allow_k0: bool = True,
    ):
        self.cost_model = cost_model or RooflineCostModel(HARDWARE_PROFILES["h200_sxm"], speedrun_optimized=True)
        self.buckets = tuple(sorted(b for b in buckets if (allow_k0 or b >= 2)))
        self.ewma_decay = ewma_decay
        self.confidence_weight = confidence_weight
        self.hysteresis_margin = hysteresis_margin
        self.probe_interval = probe_interval
        self.allow_k0 = allow_k0
        self.name = "roofline_adaptive"
        self.reset()

    def reset(self, max_block_size: int = 16) -> None:
        self.max_block_size = max_block_size
        self.alpha_hat = 0.82  # Uninformative optimistic prior (~4.5-6 accepted on step 0)
        self.current_bucket = min(max(b for b in self.buckets if b <= max_block_size), max_block_size)
        self.step_count = 0
        self.last_scores: dict[int, float] = {}

    def select_block_size(self, *, context_len: int, concurrency: int = 1) -> int:
        valid = [b for b in self.buckets if b <= self.max_block_size]
        if not valid:
            return 1

        # Evaluate expected TPOT (ms/token) across all captured CUDA-graph buckets
        scores: dict[int, float] = {}
        for b in valid:
            # Account for small b16->b_k generalization penalty documented in DFlash Table 8 (~2-3% at small B)
            gen_factor = 1.0 if b >= 8 else (0.985 if b >= 4 else 0.97)
            tau_b = expected_tau_from_alpha(self.alpha_hat * gen_factor, b)
            scores[b] = self.cost_model.expected_tpot_ms(b, tau_b, concurrency, context_len)
        self.last_scores = scores

        best_b = min(valid, key=lambda b: scores[b])
        cur_b = self.current_bucket if self.current_bucket in scores else best_b

        # Periodic upward probe if stuck at K=0 (B=1) so we detect when workload shifts back to high-tau
        if cur_b == 1 and self.probe_interval > 0 and self.step_count > 0 and (self.step_count % self.probe_interval == 0):
            probe_candidates = [b for b in valid if b >= 4]
            if probe_candidates:
                self.current_bucket = probe_candidates[0]
                return self.current_bucket

        # Hysteresis prevents unnecessary bucket switching for <3% predicted gain
        if scores[best_b] < scores[cur_b] * (1.0 - self.hysteresis_margin):
            self.current_bucket = best_b
        return self.current_bucket

    def observe(
        self,
        *,
        accepted_tokens: int,
        block_size: int,
        draft_confidences: torch.Tensor | None = None,
    ) -> None:
        self.step_count += 1
        if block_size <= 1:
            return

        # Right-censored MLE adjustment: if all (B-1) draft tokens were accepted, true alpha >= implied.
        if accepted_tokens >= block_size:
            obs_alpha = min(0.96, invert_tau_to_alpha(float(block_size) + 0.65, block_size + 2))
        else:
            # Under geometric acceptance, single-step posterior shrinkage prevents 0-accept collapse:
            # Beta-smoothed per-token acceptance rate: (accepted - 1 + 0.5) / (accepted + 0.5)
            accepted_draft = max(0, accepted_tokens - 1)
            obs_alpha = (accepted_draft + 0.6) / (accepted_draft + 1.6)

        if draft_confidences is not None and draft_confidences.numel() > 0:
            mean_conf = float(draft_confidences.float().mean().item())
            obs_alpha = (1.0 - self.confidence_weight) * obs_alpha + self.confidence_weight * mean_conf

        self.alpha_hat = self.ewma_decay * self.alpha_hat + (1.0 - self.ewma_decay) * obs_alpha


@dataclass
class DraftKVRetentionStats:
    evictions: int = 0
    reentries: int = 0
    saved_kv_block_steps: int = 0
    active_draft_kv_requests: int = 0
    evicted_requests: set[str] = field(default_factory=set)


class DraftKVRetentionController:
    """Tier-edge draft-KV release manager solving vLLM #65468 (stranded draft KV at K=0).

    When concurrency or context length pushes the adaptive scheduler into the K=0 (B=1)
    tier for `evict_after_k0_steps` consecutive steps, active requests immediately release
    their draft-KV blocks back to the shared KV pool rather than pinning ~9% of HBM until
    request completion. Re-entry is clean and tracks the exact token offset needing context
    refresh.
    """

    def __init__(
        self,
        inner: AdaptiveBlockController,
        *,
        evict_after_k0_steps: int = 3,
        blocks_per_1k_tokens: int = 64,
    ):
        self.inner = inner
        self.evict_after_k0_steps = evict_after_k0_steps
        self.blocks_per_1k_tokens = blocks_per_1k_tokens
        self.name = f"{inner.name}+kv_evict"
        self.stats = DraftKVRetentionStats()
        self._k0_streak: dict[str, int] = {}
        self._held_blocks: dict[str, int] = {}
        self._evicted_at_pos: dict[str, int] = {}

    def step_request(
        self,
        request_id: str,
        *,
        context_len: int,
        concurrency: int,
        override_block_size: int | None = None,
    ) -> dict[str, Any]:
        """Return scheduled block size and KV lifecycle action ('keep', 'evict', 'reenter', 'idle_evicted')."""
        block_size = (
            override_block_size
            if override_block_size is not None
            else self.inner.select_block_size(context_len=context_len, concurrency=concurrency)
        )
        est_blocks = max(1, int((context_len / 1000.0) * self.blocks_per_1k_tokens))

        if block_size == 1:
            self._k0_streak[request_id] = self._k0_streak.get(request_id, 0) + 1
            if request_id in self.stats.evicted_requests:
                self.stats.saved_kv_block_steps += est_blocks
                return {"block_size": 1, "kv_action": "idle_evicted", "freed_blocks": 0, "saved_blocks": est_blocks}

            if self._k0_streak[request_id] >= self.evict_after_k0_steps:
                freed = self._held_blocks.pop(request_id, est_blocks)
                self.stats.evicted_requests.add(request_id)
                self._evicted_at_pos[request_id] = context_len
                self.stats.evictions += 1
                self.stats.saved_kv_block_steps += freed
                self.stats.active_draft_kv_requests = len(self._held_blocks)
                return {"block_size": 1, "kv_action": "evict", "freed_blocks": freed, "saved_blocks": freed}

            self._held_blocks[request_id] = est_blocks
            self.stats.active_draft_kv_requests = len(self._held_blocks)
            return {"block_size": 1, "kv_action": "keep", "freed_blocks": 0, "saved_blocks": 0}

        # Speculation active (B >= 2)
        self._k0_streak[request_id] = 0
        if request_id in self.stats.evicted_requests:
            self.stats.evicted_requests.remove(request_id)
            missed_from = self._evicted_at_pos.pop(request_id, 0)
            self._held_blocks[request_id] = est_blocks
            self.stats.reentries += 1
            self.stats.active_draft_kv_requests = len(self._held_blocks)
            return {
                "block_size": block_size,
                "kv_action": "reenter",
                "resync_from_pos": missed_from,
                "freed_blocks": 0,
                "saved_blocks": 0,
            }

        self._held_blocks[request_id] = est_blocks
        self.stats.active_draft_kv_requests = len(self._held_blocks)
        return {"block_size": block_size, "kv_action": "keep", "freed_blocks": 0, "saved_blocks": 0}

    def finish_request(self, request_id: str) -> int:
        freed = self._held_blocks.pop(request_id, 0)
        self._k0_streak.pop(request_id, None)
        self._evicted_at_pos.pop(request_id, None)
        self.stats.evicted_requests.discard(request_id)
        self.stats.active_draft_kv_requests = len(self._held_blocks)
        return freed
