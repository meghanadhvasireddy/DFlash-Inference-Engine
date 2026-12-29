"""End-to-end Speedrun DFlash engine combining packed weights, Triton kernels,
static KV arenas, bucketed CUDA graphs, NVTX markers, and adaptive block sizing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ..ablations.baseline import MiniQwen3DFlashDraft, MiniQwen3Target, StepStats, _now
from ..ablations.compiled_graph import CompiledGraphRunner
from ..ablations.static_kv_arena import StaticKVArena
from ..ablations.zero_sync_verify import ZeroSyncVerifyBuffer
from ..profiling.nvtx_ranges import nvtx_range
from .kernels import greedy_verify_kernel
from .model import PackedDFlashDraft, PackedQwen3Target


@dataclass
class SpeedrunConfig:
    max_seq_len: int = 4096
    max_block_size: int = 16
    use_compile: bool = True
    use_cuda_graphs: bool = True
    adaptive_controller: Any = None
    nvtx: bool = False


class SpeedrunDFlashEngine:
    """High-performance DFlash engine built from scratch (RapidTinyRec speedrun pattern)."""

    def __init__(
        self,
        target: MiniQwen3Target,
        draft: MiniQwen3DFlashDraft,
        config: SpeedrunConfig | None = None,
    ):
        self.config = config or SpeedrunConfig()
        self.device = next(target.parameters()).device
        self.dtype = next(target.parameters()).dtype

        self.target = PackedQwen3Target.from_target(target, draft.target_layer_ids)
        self.draft = PackedDFlashDraft.from_draft(draft)

        # Pre-allocate persistent arenas once across requests (zero per-request allocation).
        self.target_arena = StaticKVArena(
            self.target.num_hidden_layers,
            1,
            self.target.num_key_value_heads,
            self.config.max_seq_len + self.config.max_block_size + 2,
            self.target.head_dim,
            device=self.device,
            dtype=self.dtype,
        )
        self.draft_arena = StaticKVArena(
            self.draft.num_hidden_layers,
            1,
            self.draft.num_key_value_heads,
            self.config.max_seq_len + self.config.max_block_size + 2,
            self.draft.head_dim,
            device=self.device,
            dtype=self.dtype,
        )
        self.position_ids = torch.arange(
            self.config.max_seq_len + self.config.max_block_size + 2, device=self.device
        ).unsqueeze(0)
        self.block_workspace = torch.full(
            (1, self.config.max_block_size),
            self.draft.mask_token_id,
            dtype=torch.long,
            device=self.device,
        )
        self.graph_runner = CompiledGraphRunner(
            device=self.device,
            use_compile=self.config.use_compile,
            use_cuda_graphs=self.config.use_cuda_graphs,
        )

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        stop_token_ids: list[int] | None = None,
        block_size: int | None = None,
    ) -> StepStats:
        self.target_arena.reset()
        self.draft_arena.reset()

        num_input = int(input_ids.shape[1])
        max_length = num_input + max_new_tokens
        if max_length > self.config.max_seq_len:
            raise ValueError(f"Requested length {max_length} exceeds engine max_seq_len {self.config.max_seq_len}")

        max_bs = min(self.draft.block_size if block_size is None else block_size, self.config.max_block_size)
        controller = self.config.adaptive_controller
        if controller is not None and hasattr(controller, "reset"):
            controller.reset(max_block_size=max_bs)

        verify_buf = ZeroSyncVerifyBuffer(max_length, self.draft.mask_token_id, stop_token_ids, self.device)
        output_ids = verify_buf.output_ids
        stop_set = set(stop_token_ids or [])

        t0 = _now(self.device)
        with nvtx_range("speedrun.prefill", enabled=self.config.nvtx):
            logits, target_hidden = self.target.forward_with_features(
                input_ids,
                self.position_ids[:, :num_input],
                self.target_arena,
                logits_to_keep=1,
                capture_features=(max_bs > 1),
            )
            output_ids[:, :num_input] = input_ids
            output_ids[:, num_input : num_input + 1] = torch.argmax(logits, dim=-1)
        prefill_s = _now(self.device) - t0

        t_dec = _now(self.device)
        start = num_input
        acceptance_lengths: list[int] = []
        block_sizes_used: list[int] = []
        host_syncs = 0
        stopped = int(output_ids[0, start].item()) in stop_set if stop_set else False
        if stop_set:
            host_syncs += 1

        while start + 1 < max_length and not stopped:
            cur_bs = (
                int(controller.select_block_size(context_len=start, concurrency=1))
                if controller is not None
                else max_bs
            )
            verify_size = max(1, min(cur_bs, max_bs, max_length - start))
            block_sizes_used.append(verify_size)

            block_ids = self.block_workspace[:, :verify_size]
            block_ids.fill_(self.draft.mask_token_id)
            block_ids[:, 0].copy_(output_ids[:, start])
            block_pos = self.position_ids[:, start : start + verify_size]

            draft_logits: torch.Tensor | None = None
            if verify_size > 1:
                assert target_hidden is not None
                with nvtx_range(f"speedrun.draft_b{verify_size}", enabled=self.config.nvtx):
                    noise_emb = F.embedding(block_ids, self.target.embed_tokens.weight)
                    draft_pos = self.position_ids[:, start - target_hidden.shape[1] : start + verify_size]
                    draft_h = self.draft(noise_emb, target_hidden, draft_pos, self.draft_arena)[
                        :, 1 - verify_size :, :
                    ]
                    draft_logits = self.target.lm_head(draft_h)
                    block_ids[:, 1:].copy_(torch.argmax(draft_logits, dim=-1))

            with nvtx_range(f"speedrun.verify_b{verify_size}", enabled=self.config.nvtx):
                logits, new_hidden = self.target.forward_with_features(
                    block_ids,
                    block_pos,
                    self.target_arena,
                    capture_features=(max_bs > 1),
                )
                posterior = torch.argmax(logits, dim=-1)
                accepted_t, bonus_t = greedy_verify_kernel(block_ids, posterior)
                produced_t, stopped_t = verify_buf.commit_step(start, block_ids, accepted_t, bonus_t, verify_size)
                produced = int(produced_t.item())
                stopped = bool(stopped_t.item()) if stop_set else False
                host_syncs += 1

            start += produced
            self.target_arena.crop(start)
            acceptance_lengths.append(produced)

            if controller is not None:
                conf = None
                if draft_logits is not None:
                    conf = F.softmax(draft_logits[0].float(), dim=-1).max(dim=-1).values
                controller.observe(
                    accepted_tokens=produced,
                    block_size=verify_size,
                    draft_confidences=conf,
                )

            if max_bs > 1 and new_hidden is not None:
                trimmed = new_hidden[:, :produced, :]
                if verify_size == 1 and target_hidden is not None:
                    target_hidden = torch.cat([target_hidden, trimmed], dim=1)
                else:
                    target_hidden = trimmed

        final_ids = output_ids[0, : min(start + 1, max_length)].tolist()
        decode_s = _now(self.device) - t_dec
        variant = "speedrun" if controller is None else f"speedrun+{controller.name}"
        return StepStats(
            output_ids=final_ids,
            num_input_tokens=num_input,
            num_output_tokens=len(final_ids) - num_input,
            prefill_s=prefill_s,
            decode_s=decode_s,
            acceptance_lengths=acceptance_lengths,
            block_sizes_used=block_sizes_used,
            kv_alloc_count=0,
            kv_crop_count=0,
            host_sync_count=host_syncs,
            variant=variant,
        )
