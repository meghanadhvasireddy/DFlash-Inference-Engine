"""Tests for the non-duplicative vLLM adaptive block narrowing & tier-edge draft-KV release patch."""

from __future__ import annotations

from dflash_engine.adaptive import DraftKVRetentionController, FixedBlockController
from dflash_engine.vllm_integration import (
    VLLMDFlashBatchState,
    VLLMDFlashRequestSlot,
    identify_non_duplicative_gaps,
    plan_vllm_dflash_step,
)


def test_tier_edge_draft_kv_eviction_and_clean_reentry():
    # Drive K=0 (B=1) for 4 steps, then ramp back to B=8 to verify clean eviction & re-entry
    class ScriptedCtrl(FixedBlockController):
        def __init__(self):
            super().__init__(16)
            self.seq = [16, 1, 1, 1, 1, 8]
            self.i = 0

        def select_block_size(self, *, context_len: int, concurrency: int = 1) -> int:
            return self.seq[min(self.i, len(self.seq) - 1)]

    ctrl = ScriptedCtrl()
    retention = DraftKVRetentionController(ctrl, evict_after_k0_steps=3)
    batch = VLLMDFlashBatchState(
        requests={
            "req_0": VLLMDFlashRequestSlot("req_0", prompt_len=4096, decoded_len=256),
            "req_1": VLLMDFlashRequestSlot("req_1", prompt_len=4096, decoded_len=512),
        }
    )

    # Step 0: B=16 -> draft KV allocated
    ctrl.i = 0
    p0 = plan_vllm_dflash_step(batch, retention)
    assert p0.scheduled_block_size == 16
    assert p0.draft_width_tokens == 32
    assert p0.active_draft_kv_blocks > 0

    # Steps 1..2: K=0 streak < 3 -> still held (hysteresis prevents thrashing)
    for step_idx in (1, 2):
        ctrl.i = step_idx
        p = plan_vllm_dflash_step(batch, retention)
        assert p.scheduled_k == 0
        assert p.draft_width_tokens == 0
        assert not p.evicted_request_ids

    # Step 3: K=0 streak == 3 -> tier-edge eviction frees ALL draft-KV blocks! (solves vLLM #65468)
    ctrl.i = 3
    p3 = plan_vllm_dflash_step(batch, retention)
    assert set(p3.evicted_request_ids) == {"req_0", "req_1"}
    assert p3.freed_draft_kv_blocks > 0
    assert p3.active_draft_kv_blocks == 0

    # Step 4: remains evicted with zero stranded blocks
    ctrl.i = 4
    p4 = plan_vllm_dflash_step(batch, retention)
    assert p4.active_draft_kv_blocks == 0
    assert p4.total_saved_block_steps > 0

    # Step 5: concurrency drops -> clean re-entry with tracked resync offset!
    ctrl.i = 5
    p5 = plan_vllm_dflash_step(batch, retention)
    assert p5.scheduled_block_size == 8
    assert p5.draft_width_tokens == 16
    assert set(p5.reentered_request_ids) == {"req_0", "req_1"}
    assert p5.active_draft_kv_blocks > 0


def test_upstream_audit_identifies_open_gaps():
    gaps = identify_non_duplicative_gaps()
    assert len(gaps) >= 3
    assert any("65468" in g["title"] or "65468" in g["rationale"] for g in gaps)
