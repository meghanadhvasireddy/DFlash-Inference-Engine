"""Unified ablation stack composer for paired A/B comparisons across rungs R0..R5."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .baseline import (
    MiniQwen3DFlashDraft,
    MiniQwen3Target,
    ReferenceDynamicCache,
    StepStats,
    _now,
    baseline_dflash_generate,
)
from .compiled_graph import CompiledGraphRunner
from .fused_kv_proj import fuse_draft_model_kv_projections
from .layer_hooks import SelectiveLayerCapture
from .static_kv_arena import StaticKVArena
from .zero_sync_verify import ZeroSyncVerifyBuffer, greedy_verify_gpu

ABLATION_RUNGS: tuple[str, ...] = (
    "r0_baseline",
    "r1_layer_hooks",
    "r2_static_kv",
    "r3_fused_kv_proj",
    "r4_zero_sync",
    "r5_compiled_graph",
)


@dataclass(frozen=True)
class AblationConfig:
    rung: str = "r5_compiled_graph"
    use_layer_hooks: bool = True
    use_static_kv: bool = True
    use_fused_kv_proj: bool = True
    use_zero_sync: bool = True
    use_compiled_graph: bool = True
    adaptive_controller: Any = None

    @classmethod
    def from_rung(cls, rung: str, *, adaptive_controller: Any = None) -> "AblationConfig":
        if rung not in ABLATION_RUNGS:
            raise ValueError(f"Unknown rung '{rung}'. Expected one of {ABLATION_RUNGS}")
        idx = ABLATION_RUNGS.index(rung)
        return cls(
            rung=rung,
            use_layer_hooks=idx >= 1,
            use_static_kv=idx >= 2,
            use_fused_kv_proj=idx >= 3,
            use_zero_sync=idx >= 4,
            use_compiled_graph=idx >= 5,
            adaptive_controller=adaptive_controller,
        )


@torch.inference_mode()
def run_ablation_generate(
    draft: MiniQwen3DFlashDraft,
    target: MiniQwen3Target,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    config: AblationConfig,
    stop_token_ids: list[int] | None = None,
    block_size: int | None = None,
    temperature: float = 0.0,
) -> StepStats:
    """Execute DFlash generation at the specified ablation rung with exact provenance metrics."""
    if config.rung == "r0_baseline" and config.adaptive_controller is None:
        return baseline_dflash_generate(
            draft,
            target,
            input_ids,
            max_new_tokens,
            stop_token_ids=stop_token_ids,
            block_size=block_size,
            temperature=temperature,
        )

    device = input_ids.device
    dtype = next(target.parameters()).dtype
    num_input_tokens = int(input_ids.shape[1])
    max_length = num_input_tokens + max_new_tokens
    max_bs = draft.block_size if block_size is None else block_size

    active_draft = fuse_draft_model_kv_projections(draft, deepcopy_model=True) if config.use_fused_kv_proj else draft

    position_ids = torch.arange(max_length + max_bs + 2, device=device).unsqueeze(0)
    if config.use_static_kv:
        target_cache: Any = StaticKVArena(
            target.num_hidden_layers,
            1,
            target.num_key_value_heads,
            max_length + max_bs + 2,
            target.head_dim,
            device=device,
            dtype=dtype,
        )
        draft_cache: Any = StaticKVArena(
            active_draft.num_hidden_layers,
            1,
            active_draft.num_key_value_heads,
            max_length + max_bs + 2,
            active_draft.head_dim,
            device=device,
            dtype=dtype,
        )
    else:
        target_cache = ReferenceDynamicCache(target.num_hidden_layers)
        draft_cache = ReferenceDynamicCache(active_draft.num_hidden_layers)

    graph_runner = (
        CompiledGraphRunner(device=device, use_compile=config.use_compiled_graph, use_cuda_graphs=False)
        if config.use_compiled_graph
        else None
    )

    verify_buf = (
        ZeroSyncVerifyBuffer(max_length, active_draft.mask_token_id, stop_token_ids, device)
        if config.use_zero_sync
        else None
    )
    output_ids = (
        verify_buf.output_ids
        if verify_buf is not None
        else torch.full((1, max_length + 1), active_draft.mask_token_id, dtype=torch.long, device=device)
    )

    ctx_mgr = (
        SelectiveLayerCapture(
            target,
            active_draft.target_layer_ids,
            hidden_size=target.hidden_size,
            max_block_size=max_bs,
            device=device,
            dtype=dtype,
        )
        if config.use_layer_hooks
        else None
    )

    controller = config.adaptive_controller
    if controller is not None and hasattr(controller, "reset"):
        controller.reset(max_block_size=max_bs)

    def _run_body(hook: SelectiveLayerCapture | None) -> StepStats:
        t0 = _now(device)
        if hook is not None:
            hook.set_enabled(max_bs > 1)
        logits, all_hidden = target(
            input_ids,
            position_ids=position_ids[:, :num_input_tokens],
            past_key_values=target_cache,
            output_hidden_states=(hook is None and max_bs > 1),
            logits_to_keep=1,
        )
        output_ids[:, :num_input_tokens] = input_ids
        output_ids[:, num_input_tokens : num_input_tokens + 1] = torch.argmax(logits, dim=-1)

        if max_bs > 1:
            if hook is not None:
                target_hidden = hook.extract(num_input_tokens).clone()
            else:
                assert all_hidden is not None
                target_hidden = torch.cat([all_hidden[lid + 1] for lid in active_draft.target_layer_ids], dim=-1)
        else:
            target_hidden = None
        target_cache.crop(num_input_tokens)
        prefill_s = _now(device) - t0

        t_dec = _now(device)
        start = num_input_tokens
        acceptance_lengths: list[int] = []
        block_sizes_used: list[int] = []
        host_syncs = 0
        stop_set = set(stop_token_ids or [])

        stopped = int(output_ids[0, start].item()) in stop_set if stop_set else False
        if stop_set:
            host_syncs += 1

        # Pre-allocate single decode block workspace when static/zero-sync is active.
        block_workspace = torch.full((1, max_bs), active_draft.mask_token_id, dtype=torch.long, device=device)

        while start + 1 < max_length and not stopped:
            cur_bs = (
                int(controller.select_block_size(context_len=start, concurrency=1))
                if controller is not None
                else max_bs
            )
            verify_size = max(1, min(cur_bs, max_bs, max_length - start))
            block_sizes_used.append(verify_size)

            block_ids = block_workspace[:, :verify_size]
            block_ids.fill_(active_draft.mask_token_id)
            block_ids[:, 0].copy_(output_ids[:, start])
            block_pos = position_ids[:, start : start + verify_size]

            draft_logits: torch.Tensor | None = None
            if verify_size > 1:
                assert target_hidden is not None
                noise_emb = F.embedding(block_ids, target.get_input_embeddings().weight)
                draft_pos = position_ids[:, start - target_hidden.shape[1] : start + verify_size]
                draft_fn = (
                    graph_runner.compile_callable("draft", active_draft)
                    if graph_runner is not None
                    else active_draft
                )
                draft_h = draft_fn(
                    noise_embedding=noise_emb,
                    target_hidden=target_hidden,
                    position_ids=draft_pos,
                    past_key_values=draft_cache,
                    ephemeral_noise_kv=config.use_static_kv,
                )[:, 1 - verify_size :, :]
                if not config.use_static_kv:
                    draft_cache.crop(start)
                draft_logits = target.lm_head(draft_h)
                block_ids[:, 1:].copy_(torch.argmax(draft_logits, dim=-1))

            if hook is not None:
                hook.set_enabled(max_bs > 1)
            logits, all_hidden = target(
                block_ids,
                position_ids=block_pos,
                past_key_values=target_cache,
                output_hidden_states=(hook is None and max_bs > 1),
            )

            if config.use_zero_sync and verify_buf is not None:
                accepted_t, bonus_t = greedy_verify_gpu(block_ids, logits)
                produced_t, stopped_t = verify_buf.commit_step(start, block_ids, accepted_t, bonus_t, verify_size)
                # Note: in eager Python outer loop we read `produced` once per step to slice KV;
                # inside CUDA-graph/Triton speedrun engine the cursor stays 100% on-device.
                produced = int(produced_t.item())
                stopped = bool(stopped_t.item()) if stop_set else False
                host_syncs += 1
            else:
                posterior = torch.argmax(logits, dim=-1)
                if verify_size > 1:
                    accepted = int(
                        (block_ids[:, 1:] == posterior[:, :-1]).to(torch.int32).cumprod(dim=1).sum(dim=1)[0].item()
                    )
                    host_syncs += 1
                else:
                    accepted = 0
                bonus = posterior[0, accepted]
                output_ids[:, start : start + accepted + 1] = block_ids[:, : accepted + 1]
                output_ids[0, start + accepted + 1] = bonus
                produced = min(accepted + 1, max_length - start - 1)
                if stop_set:
                    produced_tokens = output_ids[0, start + 1 : start + produced + 1].tolist()
                    host_syncs += 1
                    for idx, tok in enumerate(produced_tokens):
                        if tok in stop_set:
                            produced = idx + 1
                            stopped = True
                            break

            start += produced
            target_cache.crop(start)
            acceptance_lengths.append(produced)

            if controller is not None:
                conf = None
                if draft_logits is not None:
                    probs = F.softmax(draft_logits[0].float(), dim=-1)
                    conf = probs.max(dim=-1).values
                controller.observe(
                    accepted_tokens=produced,
                    block_size=verify_size,
                    draft_confidences=conf,
                )

            if max_bs > 1:
                if hook is not None:
                    new_hidden = hook.extract(produced).clone()
                else:
                    assert all_hidden is not None
                    new_hidden = torch.cat(
                        [all_hidden[lid + 1][:, :produced, :] for lid in active_draft.target_layer_ids], dim=-1
                    )
                if verify_size == 1 and target_hidden is not None:
                    # Draft pass was skipped on this step; preserve unconsumed context features
                    # so draft KV cache positions remain contiguous on the next draft step.
                    target_hidden = torch.cat([target_hidden, new_hidden], dim=1)
                else:
                    target_hidden = new_hidden

        final_ids = output_ids[0, : min(start + 1, max_length)].tolist()
        decode_s = _now(device) - t_dec
        return StepStats(
            output_ids=final_ids,
            num_input_tokens=num_input_tokens,
            num_output_tokens=len(final_ids) - num_input_tokens,
            prefill_s=prefill_s,
            decode_s=decode_s,
            acceptance_lengths=acceptance_lengths,
            block_sizes_used=block_sizes_used,
            kv_alloc_count=target_cache.alloc_count + draft_cache.alloc_count,
            kv_crop_count=target_cache.crop_count + draft_cache.crop_count,
            host_sync_count=host_syncs,
            variant=config.rung if controller is None else f"{config.rung}+{controller.name}",
        )

    if ctx_mgr is not None:
        with ctx_mgr as hook:
            return _run_body(hook)
    return _run_body(None)
