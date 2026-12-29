"""Self-contained vLLM V1 DFlash Speculative Scheduler Patch (non-duplicative upstream proposal).

Targets TWO open vLLM gaps simultaneously without duplicating AdaFlash (#63532):
  1. Training-free 2D-roofline dynamic draft-block width selection snapped to captured
     CUDA-graph buckets `K in {0, 1, 3, 7, 11, 15}` (block_size = K + 1), complementing #66612.
  2. Tier-edge Draft-KV block release & clean offset-tracked re-entry when batch concurrency
     or context pressure holds K=0 for >= `evict_after_k0_steps` steps (directly addressing #65468).

Designed as a clean, framework-decoupled scheduler kernel that plugs directly into
vLLM V1's `Scheduler` / `DraftModelRunner.propose()` hook and is 100% unit-tested offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..adaptive.controller import DraftKVRetentionController, EntropyRooflineController
from ..adaptive.cost_model import HARDWARE_PROFILES, RooflineCostModel


@dataclass
class VLLMDFlashRequestSlot:
    request_id: str
    prompt_len: int
    decoded_len: int = 0
    draft_kv_allocated_blocks: int = 0
    draft_kv_synced_pos: int = 0
    draft_kv_evicted: bool = False
    finished: bool = False

    @property
    def context_len(self) -> int:
        return self.prompt_len + self.decoded_len


@dataclass
class VLLMDFlashStepPlan:
    scheduled_block_size: int     # B = K + 1 (B=1 means K=0, pure target decode)
    scheduled_k: int              # Number of speculative draft tokens (B - 1)
    draft_width_tokens: int       # Total draft query tokens across active batch (narrowed per #66612!)
    evicted_request_ids: list[str]
    reentered_request_ids: list[str]
    freed_draft_kv_blocks: int
    active_draft_kv_blocks: int
    total_saved_block_steps: int


@dataclass
class VLLMDFlashBatchState:
    requests: dict[str, VLLMDFlashRequestSlot] = field(default_factory=dict)
    total_kv_pool_blocks: int = 4096
    tokens_per_kv_block: int = 16
    draft_kv_layers_ratio: float = 5.0 / 36.0  # Qwen3-8B DFlash: 5 draft layers vs 36 target layers

    def active_requests(self) -> list[VLLMDFlashRequestSlot]:
        return [r for r in self.requests.values() if not r.finished]

    def total_draft_kv_blocks(self) -> int:
        return sum(r.draft_kv_allocated_blocks for r in self.active_requests())


def plan_vllm_dflash_step(
    batch: VLLMDFlashBatchState,
    retention: DraftKVRetentionController,
    *,
    max_block_size: int = 16,
) -> VLLMDFlashStepPlan:
    """Compute a unified batch step plan: narrowed draft block width + tier-edge KV release."""
    active = batch.active_requests()
    concurrency = len(active)
    if concurrency == 0:
        return VLLMDFlashStepPlan(1, 0, 0, [], [], 0, 0, retention.stats.saved_kv_block_steps)

    # Batch-uniform width uses mean context length (matches vLLM CUDA-graph uniform verify step)
    mean_ctx = int(sum(r.context_len for r in active) / concurrency)
    scheduled_b = min(
        retention.inner.select_block_size(context_len=mean_ctx, concurrency=concurrency),
        max_block_size,
    )
    scheduled_k = max(0, scheduled_b - 1)

    evicted_ids: list[str] = []
    reentered_ids: list[str] = []
    freed_blocks = 0

    for req in active:
        decision = retention.step_request(
            req.request_id,
            context_len=req.context_len,
            concurrency=concurrency,
            override_block_size=scheduled_b,
        )
        action = decision["kv_action"]
        req_blocks = max(
            1,
            int(
                (req.context_len / batch.tokens_per_kv_block) * batch.draft_kv_layers_ratio
            ),
        )
        if action == "evict":
            freed_blocks += req.draft_kv_allocated_blocks or req_blocks
            req.draft_kv_allocated_blocks = 0
            req.draft_kv_evicted = True
            evicted_ids.append(req.request_id)
        elif action == "idle_evicted":
            req.draft_kv_allocated_blocks = 0
            req.draft_kv_evicted = True
        elif action == "reenter":
            req.draft_kv_evicted = False
            req.draft_kv_allocated_blocks = req_blocks
            req.draft_kv_synced_pos = decision.get("resync_from_pos", 0)
            reentered_ids.append(req.request_id)
        else:
            req.draft_kv_allocated_blocks = req_blocks

    # Narrowed draft tokens: when K=0, zero draft query tokens are launched!
    draft_width_tokens = 0 if scheduled_k == 0 else concurrency * scheduled_b
    return VLLMDFlashStepPlan(
        scheduled_block_size=scheduled_b,
        scheduled_k=scheduled_k,
        draft_width_tokens=draft_width_tokens,
        evicted_request_ids=evicted_ids,
        reentered_request_ids=reentered_ids,
        freed_draft_kv_blocks=freed_blocks,
        active_draft_kv_blocks=batch.total_draft_kv_blocks(),
        total_saved_block_steps=retention.stats.saved_kv_block_steps,
    )


def make_default_vllm_patch_controller(
    hardware_key: str = "h200_sxm",
    evict_after_k0_steps: int = 3,
) -> DraftKVRetentionController:
    cm = RooflineCostModel(HARDWARE_PROFILES[hardware_key], speedrun_optimized=True)
    inner = EntropyRooflineController(cm, allow_k0=True)
    return DraftKVRetentionController(inner, evict_after_k0_steps=evict_after_k0_steps)
